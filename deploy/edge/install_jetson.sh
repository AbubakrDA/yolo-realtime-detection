#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
INSTALL_DIR="${INSTALL_DIR:-/opt/yolo-edge}"

if ! command -v tegrastats >/dev/null 2>&1; then
  echo "tegrastats was not found. Run this installer on a Jetson Linux host." >&2
  exit 1
fi
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev python3-opencv libopenblas-dev
if ! id -u yolo-edge >/dev/null 2>&1; then
  sudo useradd --system --home-dir "$INSTALL_DIR" --shell /usr/sbin/nologin yolo-edge
fi
sudo usermod -a -G video yolo-edge
sudo mkdir -p "$INSTALL_DIR" /etc/yolo-edge "$INSTALL_DIR/results/iot" "$INSTALL_DIR/weights"
sudo cp -a "$ROOT_DIR/src" "$ROOT_DIR/configs" "$ROOT_DIR/deploy" "$ROOT_DIR/scripts" "$ROOT_DIR/pyproject.toml" "$ROOT_DIR/README.md" "$INSTALL_DIR/"
sudo python3 -m venv "$INSTALL_DIR/.venv"
sudo "$INSTALL_DIR/.venv/bin/pip" install --upgrade pip
# Install the JetPack-matched CUDA PyTorch wheel before this package.
sudo "$INSTALL_DIR/.venv/bin/pip" install "$INSTALL_DIR[edge]"
if [ ! -f /etc/yolo-edge/edge.yaml ]; then
  sudo cp "$INSTALL_DIR/configs/edge.yaml" /etc/yolo-edge/edge.yaml
  echo "Edit /etc/yolo-edge/edge.yaml. Use scripts/export_edge.py with the jetson-orin-nano profile."
fi
sudo install -m 0644 "$INSTALL_DIR/deploy/edge/yolo-edge.service" /etc/systemd/system/yolo-edge.service
sudo chown -R yolo-edge:yolo-edge "$INSTALL_DIR"
sudo systemctl daemon-reload
sudo systemctl enable --now yolo-edge.service
echo "YOLO edge service installed. Logs: sudo journalctl -u yolo-edge -f"
