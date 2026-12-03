"""A faithful emulation of the ORIGINAL robot firmware's network behaviour (deliberately vulnerable).

The 2017 Arduino + ESP8266 sketch (AT firmware, CIPMUX=1, CIPSERVER on port 80):
  * accepts `GET /?robot=FWD|REV|LFT|RGT|STP` from anyone - no authentication;
  * plain HTTP, so every command is readable and replayable;
  * never sends an HTTP response and never closes the connection
    (no AT+CIPSEND / AT+CIPCLOSE), so each client holds one of the ESP8266's
    5 link slots until it gives up;
  * keeps the motors in the last commanded state forever - no watchdog.

This emulation reproduces exactly those behaviours, bound to 127.0.0.1 only,
driving simulated motors. It exists to be attacked in the lab (guardian-drive range).
"""
from __future__ import annotations

import asyncio
import threading

from . import require_loopback

MAX_LINKS = 5  # ESP8266 AT firmware: up to 5 simultaneous connections in multi-connection mode
COMMANDS = {"FWD": (1.0, 1.0), "REV": (-1.0, -1.0), "LFT": (0.0, 1.0), "RGT": (1.0, 0.0), "STP": (0.0, 0.0)}


class LegacyRobot:
    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        require_loopback(host)
        self.host, self.port = host, port
        self.motors = (0.0, 0.0)
        self.commands_seen: list[str] = []
        self.links = 0
        self.refused = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server = None
        self._ready = threading.Event()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.links >= MAX_LINKS:
            self.refused += 1  # "busy" - the ESP8266 drops new links when all slots are taken
            writer.close()
            return
        self.links += 1
        try:
            data = b""
            while b"\r\n" not in data and len(data) < 2048:
                chunk = await reader.read(512)
                if not chunk:
                    return
                data += chunk
            line = data.split(b"\r\n", 1)[0].decode(errors="replace")
            if "?robot=" in line:
                cmd = line.split("?robot=", 1)[1].split(" ", 1)[0][:3]
                if cmd in COMMANDS:
                    self.motors = COMMANDS[cmd]
                    self.commands_seen.append(cmd)
            # Firmware never answers and never closes: hold the link until the client leaves.
            while await reader.read(512):
                pass
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            self.links -= 1
            writer.close()

    def start(self) -> "LegacyRobot":
        def run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._server = self._loop.run_until_complete(asyncio.start_server(self._handle, self.host, self.port))
            self.port = self._server.sockets[0].getsockname()[1]
            self._ready.set()
            self._loop.run_forever()

        threading.Thread(target=run, name="legacy-robot", daemon=True).start()
        self._ready.wait(5)
        return self

    def stop(self) -> None:
        if self._loop:
            if self._server is not None:
                self._loop.call_soon_threadsafe(self._server.close)
            self._loop.call_soon_threadsafe(self._loop.stop)
