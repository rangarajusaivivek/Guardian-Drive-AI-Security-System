#!/usr/bin/env bash
# Guardian Drive installer for Raspberry Pi OS (64-bit, Bookworm or newer).
#
#   git clone https://github.com/rangarajusaivivek/Guardian-Drive-AI-Security-System.git ~/guardian-drive && cd ~/guardian-drive && ./scripts/install.sh
#
# What it does:
#   1. installs system packages (picamera2, gpiozero/lgpio) from apt
#   2. creates a virtualenv that can see those system packages
#   3. installs Guardian Drive with NumPy pinned to the system's major version
#      (picamera2 from apt is compiled against it - mixing 1.x and 2.x breaks the camera)
#   4. downloads the AI model, creates a TLS certificate, asks for a password
#   5. installs and starts a hardened systemd service
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_USER="${SUDO_USER:-$USER}"
cd "$APP_DIR"

say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[!] %s\033[0m\n' "$*"; }

if [[ "$(uname -m)" != "aarch64" ]]; then
  warn "This is not a 64-bit OS ($(uname -m)). Use Raspberry Pi OS (64-bit) - the AI runtime needs it."
  read -rp "Continue anyway? [y/N] " a; [[ "$a" == [yY] ]] || exit 1
fi
if ! grep -q "Raspberry Pi" /proc/device-tree/model 2>/dev/null; then
  warn "No Raspberry Pi detected - the service will run in simulator mode."
fi

say "Installing system packages"
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip python3-numpy python3-picamera2 \
     python3-gpiozero python3-lgpio libatlas-base-dev 2>/dev/null || \
sudo apt-get install -y python3-venv python3-pip python3-numpy python3-picamera2 python3-gpiozero python3-lgpio

say "Creating virtual environment (.venv, with access to system picamera2)"
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip wheel >/dev/null

NUMPY_MAJOR="$(/usr/bin/python3 -c 'import numpy; print(numpy.__version__.split(".")[0])')"
CONSTRAINTS="$(mktemp)"
if [[ "$NUMPY_MAJOR" == "1" ]]; then
  # Bookworm: system NumPy 1.x. OpenCV >= 4.12 wheels require NumPy 2.
  printf 'numpy<2\nopencv-python-headless<4.12\n' > "$CONSTRAINTS"
else
  printf 'numpy>=2\n' > "$CONSTRAINTS"
fi
say "Installing Guardian Drive (system NumPy $NUMPY_MAJOR.x)"
.venv/bin/pip install -c "$CONSTRAINTS" -e ".[pi]"
rm -f "$CONSTRAINTS"

[[ -f config/guardian.toml ]] || { cp config/guardian.example.toml config/guardian.toml; say "Created config/guardian.toml"; }

say "Downloading the AI model"
.venv/bin/guardian-drive download-model

if [[ ! -f data/tls/cert.pem ]]; then
  say "Generating TLS certificate"
  .venv/bin/guardian-drive gen-cert
fi

if ! grep -q password_hash data/secrets.toml 2>/dev/null; then
  say "Set the dashboard password"
  .venv/bin/guardian-drive set-password
fi
chmod 700 data
chown -R "$RUN_USER":"$RUN_USER" data models config

say "Hardware self-test"
.venv/bin/guardian-drive selftest || warn "Self-test reported problems - see docs/HARDWARE.md"

say "Installing systemd service"
sed -e "s|@USER@|$RUN_USER|g" -e "s|@APP_DIR@|$APP_DIR|g" deploy/guardian-drive.service \
  | sudo tee /etc/systemd/system/guardian-drive.service >/dev/null
sudo usermod -aG video,gpio "$RUN_USER" || true
sudo systemctl daemon-reload
sudo systemctl enable --now guardian-drive

IP="$(hostname -I | awk '{print $1}')"
say "Done. Open https://${IP}:8443  (or https://$(hostname).local:8443)"
echo "    Logs:    journalctl -u guardian-drive -f"
echo "    Remote access: use Tailscale/WireGuard - never port-forward the dashboard (see docs/SECURITY.md)."
