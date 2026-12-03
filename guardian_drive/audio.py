"""Sound events (v3): smoke / CO alarms, glass breaking, loud noises.

The camera can't see a smoke alarm going off in the next room or a window breaking behind the
robot - a microphone can.

* Smoke / CO alarms follow standard temporal patterns (ISO 8201 / NFPA 72): smoke "T3" = three
  ~0.5 s beeps then a pause; CO "T4" = four short ~0.1 s beeps then a pause, typically at 3-3.5 kHz.
  A Goertzel tone tracker finds beeps in that band and matches the pattern - no ML needed.
* Glass breaking: a gradient-boosted classifier on log-mel statistics, trained and cross-validated
  on the ESC-50 dataset (benchmarks/train_glass_model.py), shipped as JSON like the fall model.
* Loud noise: level jump well above the room's running background.

Real microphones: any USB mic via `sounddevice` (pip install sounddevice). Audio never leaves the
robot and is not recorded - only event labels are.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SR = 16000
N_MELS = 32
GLASS_FEATURES = [f"mel{i}_{s}" for s in ("mean", "std", "max") for i in range(N_MELS)] + [
    "centroid_mean", "centroid_max", "flux_max", "flux_mean", "hf_ratio_max", "hf_ratio_mean",
    "rms_max_db", "rms_range_db", "onset_peak", "zcr_mean"]


# ----------------------------------------------------------------------------- features
def _mel_filterbank(sr: int = SR, n_fft: int = 512, n_mels: int = N_MELS, fmin: float = 50, fmax: float = 8000):
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        a, b, c = bins[m - 1], bins[m], bins[m + 1]
        for k in range(a, b):
            fb[m - 1, k] = (k - a) / max(1, b - a)
        for k in range(b, c):
            fb[m - 1, k] = (c - k) / max(1, c - b)
    return fb


_FB = _mel_filterbank()
_WIN = np.hanning(512)


def stft_power(x: np.ndarray, n_fft: int = 512, hop: int = 256) -> np.ndarray:
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * _WIN
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2


def glass_features(x: np.ndarray) -> np.ndarray:
    """Features over a clip/window of mono audio at 16 kHz (float in [-1, 1])."""
    x = x.astype(np.float64)
    p = stft_power(x)
    mel = np.log(p @ _FB.T + 1e-10)
    freqs = np.linspace(0, SR / 2, p.shape[1])
    tot = p.sum(1) + 1e-12
    centroid = (p * freqs).sum(1) / tot
    hf = p[:, freqs > 4000].sum(1) / tot
    flux = np.maximum(0, np.diff(mel, axis=0)).sum(1) if len(mel) > 1 else np.zeros(1)
    rms_db = 10 * np.log10(tot / p.shape[1] + 1e-12)
    zc = np.mean(np.abs(np.diff(np.sign(x)))) / 2
    onset = float(flux.max() / (flux.mean() + 1e-6)) if len(flux) else 0.0
    return np.concatenate([mel.mean(0), mel.std(0), mel.max(0), [
        centroid.mean(), centroid.max(), flux.max(), flux.mean(), hf.max(), hf.mean(),
        rms_db.max(), rms_db.max() - np.percentile(rms_db, 10), onset, zc]])


# ----------------------------------------------------------------------------- alarm patterns
def goertzel_power(x: np.ndarray, freq: float, sr: int = SR) -> float:
    k = 2 * math.cos(2 * math.pi * freq / sr)
    s1 = s2 = 0.0
    for v in x:
        s0 = v + k * s1 - s2
        s2, s1 = s1, s0
    return s1 * s1 + s2 * s2 - k * s1 * s2


class AlarmPatternDetector:
    """Tracks 2.8-3.8 kHz tones in 20 ms frames and matches smoke (T3) / CO (T4) beep patterns."""

    FRAME = 320  # 20 ms

    def __init__(self) -> None:
        self.on = False
        self.beeps: deque = deque(maxlen=12)   # (start_s, duration_s)
        self._start = 0.0
        self._t = 0.0
        self._noise = 1e-6

    def _tone_ratio(self, fr: np.ndarray) -> float:
        p = np.abs(np.fft.rfft(fr * np.hanning(len(fr)))) ** 2
        f = np.fft.rfftfreq(len(fr), 1 / SR)
        band = p[(f >= 2800) & (f <= 3800)]
        return float(band.max() / (p.sum() + 1e-12)) if len(band) else 0.0

    def feed(self, x: np.ndarray) -> str | None:
        event = None
        for k in range(0, len(x) - self.FRAME + 1, self.FRAME):
            fr = x[k:k + self.FRAME]
            ratio = self._tone_ratio(fr)
            loud = float(np.mean(fr ** 2)) > 4 * self._noise
            tone = ratio > 0.25 and loud
            if not tone:
                self._noise = 0.99 * self._noise + 0.01 * float(np.mean(fr ** 2))
            if tone and not self.on:
                self.on, self._start = True, self._t
            elif not tone and self.on:
                self.on = False
                dur = self._t - self._start
                if dur >= 0.05:
                    self.beeps.append((self._start, dur))
                    event = self._match() or event
            self._t += self.FRAME / SR
        return event

    def _match(self) -> str | None:
        b = list(self.beeps)
        # T4 (CO): four beeps ~0.1 s, gaps ~0.1 s
        if len(b) >= 4:
            last4 = b[-4:]
            if all(0.05 <= d <= 0.2 for _, d in last4) and \
                    all(0.05 <= last4[i + 1][0] - (last4[i][0] + last4[i][1]) <= 0.25 for i in range(3)):
                self.beeps.clear()
                return "co_alarm"
        # T3 (smoke): three beeps ~0.5 s, gaps ~0.5 s
        if len(b) >= 3:
            last3 = b[-3:]
            if all(0.35 <= d <= 0.7 for _, d in last3) and \
                    all(0.3 <= last3[i + 1][0] - (last3[i][0] + last3[i][1]) <= 0.75 for i in range(2)):
                self.beeps.clear()
                return "smoke_alarm"
        return None


# ----------------------------------------------------------------------------- glass model
class GlassClassifier:
    def __init__(self, path: Path) -> None:
        from .vision.fall_model import FallClassifier
        model = json.loads(Path(path).read_text())
        self._m = FallClassifier(model, features=GLASS_FEATURES)  # same JSON tree format, no pickle
        self.threshold = self._m.threshold
        self.meta = model.get("meta", {})

    def proba(self, window: np.ndarray) -> float:
        return self._m.proba(glass_features(window))


# ----------------------------------------------------------------------------- monitor
class SyntheticAudio:
    """Simulator microphone: room noise plus injectable events."""

    def __init__(self, seed: int = 3) -> None:
        self.rng = np.random.default_rng(seed)
        self._queue: deque = deque()
        self._lock = threading.Lock()

    def inject(self, kind: str) -> None:
        x = make_sound(kind, self.rng)
        block = SR // 2
        with self._lock:
            self._queue.extend(x[k:k + block] for k in range(0, len(x), block))

    def read(self, n: int) -> np.ndarray:
        with self._lock:
            chunk = self._queue.popleft() if self._queue else None
        noise = self.rng.normal(0, 0.003, n)
        if chunk is None:
            return noise
        out = noise.copy()
        out[:min(n, len(chunk))] += chunk[:n]
        return out


def make_sound(kind: str, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    t = lambda d: np.arange(int(d * SR)) / SR  # noqa: E731
    if kind == "smoke_alarm":  # T3 at 3.1 kHz, twice
        beep, gap = 0.4 * np.sin(2 * np.pi * 3100 * t(0.5)), np.zeros(int(0.5 * SR))
        cyc = np.concatenate([beep, gap, beep, gap, beep, np.zeros(int(1.5 * SR))])
        return np.concatenate([cyc, cyc])
    if kind == "co_alarm":  # T4 at 3.3 kHz
        beep, gap = 0.4 * np.sin(2 * np.pi * 3300 * t(0.1)), np.zeros(int(0.1 * SR))
        cyc = np.concatenate([beep, gap] * 4 + [np.zeros(int(5 * SR))])
        return cyc
    if kind == "glass":  # impact transient + decaying high-frequency shards
        n = int(1.2 * SR)
        env = np.exp(-np.arange(n) / (0.12 * SR))
        x = rng.normal(0, 0.6, n) * env
        for f in rng.uniform(3500, 7500, 12):
            x += 0.15 * np.sin(2 * np.pi * f * np.arange(n) / SR) * np.exp(-np.arange(n) / (rng.uniform(0.05, 0.4) * SR))
        return np.clip(x, -1, 1)
    if kind == "loud":
        return np.clip(rng.normal(0, 0.5, int(0.6 * SR)), -1, 1)
    raise ValueError(kind)


class SoundMonitor:
    """Reads 0.5 s blocks; runs alarm-pattern, glass and loudness detectors; reports events."""

    def __init__(self, source, glass: GlassClassifier | None = None, on_event=None) -> None:
        self.source = source
        self.glass = glass
        self.alarm = AlarmPatternDetector()
        self.on_event = on_event or (lambda kind, detail: None)
        self._buf: deque = deque(maxlen=2)  # last two 0.5 s blocks = 1 s window for glass
        self._bg_db = -60.0
        self.level_db = -90.0
        self.events: list[tuple[float, str]] = []
        self._cool: dict[str, float] = {}
        self._running = False

    def _emit(self, kind: str, detail: str) -> None:
        now = time.monotonic()
        if now - self._cool.get(kind, 0) < 10:
            return
        self._cool[kind] = now
        self.events.append((time.time(), kind))
        self.events = self.events[-30:]
        self.on_event(kind, detail)

    def process(self, block: np.ndarray) -> None:
        rms = float(np.sqrt(np.mean(block ** 2)) + 1e-9)
        self.level_db = 20 * math.log10(rms)
        ev = self.alarm.feed(block)
        if ev:
            self._emit(ev, "standard alarm beep pattern heard")
        self._buf.append(block)
        if self.glass is not None and len(self._buf) == 2:
            win = np.concatenate(self._buf)
            if self.level_db > self._bg_db + 12:
                p = self.glass.proba(win)
                if p >= self.glass.threshold:
                    self._emit("glass_break", f"glass-break classifier p={p:.2f}")
        if self.level_db > self._bg_db + 30 and self.level_db > -25:
            self._emit("loud_noise", f"{self.level_db - self._bg_db:.0f} dB above background")
        if self.level_db < self._bg_db + 6:
            self._bg_db = 0.98 * self._bg_db + 0.02 * self.level_db

    def start(self) -> "SoundMonitor":
        self._running = True

        def loop():
            while self._running:
                try:
                    self.process(self.source.read(SR // 2))
                except Exception:
                    log.exception("audio block failed")
                    time.sleep(1)
                if isinstance(self.source, SyntheticAudio):
                    time.sleep(0.5)
        threading.Thread(target=loop, name="audio", daemon=True).start()
        return self

    def stop(self) -> None:
        self._running = False


class MicrophoneSource:
    def __init__(self, device=None) -> None:
        import sounddevice as sd  # type: ignore
        self._q: deque = deque(maxlen=20)
        self._ev = threading.Event()

        def cb(indata, frames, t, status):
            self._q.append(indata[:, 0].copy())
            self._ev.set()
        self._stream = sd.InputStream(samplerate=SR, channels=1, blocksize=SR // 2, callback=cb, device=device)
        self._stream.start()

    def read(self, n: int) -> np.ndarray:
        while not self._q:
            self._ev.wait(1.0)
            self._ev.clear()
        return self._q.popleft()
