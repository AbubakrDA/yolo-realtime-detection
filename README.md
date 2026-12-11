# YOLO Real-Time Detection

[![CI workflow](https://img.shields.io/badge/CI-GitHub%20Actions-blue?logo=githubactions)](.github/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: AGPL v3+](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg)](LICENSE)

A polished Streamlit demo and reproducible research tool for real-time object
detection with Ultralytics YOLO. It includes browser WebRTC webcam inference,
image/video workflows, object tracking, exports, and deterministic model/format
benchmarks. Set `MODE=standalone` to keep the original single-node workflows;
set `MODE=iot` to use the fleet dashboard.

> **Demo media:** add a short screen recording at
> [`docs/images/demo.gif`](docs/images/demo.gif). Large demo media is not stored
> in the source distribution.

## Features

- **Live Webcam:** browser camera via `streamlit-webrtc` and WebRTC (no
  `cv2.VideoCapture` webcam loop), annotated frames, FPS and latency overlay.
- **Video Upload:** process MP4/AVI and supported video files with progress,
  annotated MP4 download, and frame detections exported as CSV/JSON.
- **Image Upload:** one or many images, original/annotated side-by-side gallery,
  class counts, and detection table.
- **Stream URL:** bounded RTSP/direct HTTP stream processing with clear failures;
  YouTube URLs can be resolved with the optional `youtube` dependency extra.
- **Tracking:** persistent ByteTrack or BoT-SORT IDs with per-class unique IDs
  available in exports.
- **Controls:** model family/size, custom `.pt` weights, confidence, IoU, image
  size, device, classes, detection cap, half precision, and tracker. Presets
  include YOLO26 `n/s/m/l/x` and YOLO11 fallback `n/s/m`.
- **Analytics:** class-count charts, rolling FPS chart helper, and detection
  tables.
- **Research benchmark:** PyTorch and ONNX, warm-up and timed runs, latency
  mean/p50/p95, inverse-mean FPS, parameter/GFLOP metadata, optional
  mAP50–95, latency/accuracy visualization, and environment manifests.
- **Typed core:** Streamlit-independent inference, export, and metrics modules;
  pytest tests use small NumPy images and model doubles, avoiding weight
  downloads in ordinary CI.

## IoT Mode

IoT Mode extends the detector to multi-camera edge agents, spatial alert rules,
durable offline MQTT event buffering, a validated MQTT API, a FastAPI control
plane, InfluxDB/Grafana telemetry, and authenticated fleet pages for devices,
zones, events, and OTA commands. The edge agent publishes compact detection
metadata (not video frames); an event may include a configured size-capped JPEG
snapshot.

### One-command local demo

Prerequisites: Docker Desktop / Docker Compose v2 and Python. Windows
PowerShell:

```powershell
.\scripts\iot_up.ps1
```

Or, with GNU Make:

```bash
make iot-up
```

The bootstrap creates random local API/Influx/Grafana credentials in ignored
`.env` without replacing supplied values. Compose starts Mosquitto, InfluxDB,
Grafana, MQTT ingest, the API, IoT dashboard, and a simulated edge camera. The
simulator reads `data/samples/demo.mp4` when present and otherwise generates a
moving synthetic scene, so the first run needs no model download or camera.
Open [the dashboard](http://localhost:8501) and choose **Devices** or **Events**.
The deployment guide covers Grafana, credentials, cameras, troubleshooting, and
the production broker checklist.

The local demo's Mosquitto listener is intentionally anonymous but only binds
host loopback. It is not a production profile. For deployed networks, configure
broker ACLs and TLS, rotate credentials, and restrict OTA download hosts.

### IoT dashboard pages

- **Devices:** review each node's online state, last heartbeat, CPU/RAM/GPU,
  temperature, FPS, cameras, and model version.
- **Zones Editor:** draw a polygon or crossing line over the latest available
  alert snapshot (or a coordinate canvas), save the validated rule, and
  optionally publish a `reload_rules` command.
- **Events:** filter the retained alert log, inspect bounded snapshots, and
  export event rows as CSV.
- **Remote Control:** send allow-listed inference, model, restart, and rules
  commands; inspect their success/error acknowledgements.

### Optional IoT dependencies and services

```powershell
python -m pip install -e ".[edge,server,dashboard,dev]"
```

The `edge` extra provides MQTT, device health, geometry, and HTTP client support;
`server` provides FastAPI, Uvicorn, MQTT, and InfluxDB; `dashboard` adds the
polygon drawing canvas. Telegram can be installed separately with
`python -m pip install -e ".[alerts]"`. Backend services run separately:

```powershell
uvicorn services.api.main:app --host 127.0.0.1 --port 8000
python -m services.ingest.main
python scripts/simulate_devices.py --devices 3 --mqtt-host localhost
```

For a physical Linux edge node, edit `configs/edge.yaml` and the rules YAML, then
use `deploy/edge/install_rpi.sh` or `deploy/edge/install_jetson.sh`. Export
device-optimized models with `scripts/export_edge.py --profile jetson-orin-nano`.
Use an externally provided API key (`API_KEY`) and set `OTA_ALLOWED_HOSTS` on
the edge before permitting remote weight downloads.

## Architecture

```mermaid
flowchart LR
    subgraph Standalone["MODE=standalone"]
        Browser[Browser] -->|WebRTC| Live[Live Webcam page]
        Upload[Images / videos / stream URL] --> UI[Streamlit pages 1–5]
        Live --> Processor[VideoProcessor]
        UI --> Detector[Detector]
        Processor --> Detector
        Detector --> YOLO[Ultralytics YOLO]
        YOLO --> Results[Typed detections]
        Results --> Annotator[OpenCV annotation]
        Results --> Exports[CSV / JSON / MP4]
        CLI[Benchmark CLI / UI] --> Runner[BenchmarkRunner]
        Runner --> Detector
        Runner --> Output[CSV + config/environment JSON]
    end
    subgraph IoT["MODE=iot"]
        Cameras[USB / CSI / RTSP / ESP32-CAM] --> Edge[Edge Agent: YOLO + rules]
        Edge -->|QoS 0 detections, QoS 1 events| MQTT[Mosquitto]
        Edge -->|heartbeat + LWT| MQTT
        Edge -->|offline SQLite replay| MQTT
        MQTT --> Ingest[Ingest service]
        Ingest --> SQLite[(SQLite query index)]
        Ingest --> Influx[(InfluxDB 2.x)]
        SQLite --> API[FastAPI control plane]
        API --> Dashboard[Streamlit fleet pages 6–9]
        Influx --> Grafana[Grafana]
        Edge --> Alerts[Telegram / SMTP / webhook]
        Dashboard -->|config / OTA / rules commands| API
        MQTT -->|command acknowledgements| Ingest
        API -->|MQTT commands| MQTT
        API[FastAPI + API key + rate limit] --> Cloud[Optional cloud inference]
    end
```

See [architecture notes](docs/architecture.md), the [MQTT message API](docs/mqtt_api.md),
[IoT deployment guide](docs/iot_deployment.md), and the detailed
[benchmark protocol](docs/benchmark_protocol.md).

## Quickstart

Python **3.11** is the supported runtime. The default checkpoint is
`yolo26n.pt`; Ultralytics downloads it on the first inference if it is not
already cached. Model weights are not committed.

### pip

```bash
cd yolo-realtime-detection
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env  # On PowerShell: Copy-Item .env.example .env
streamlit run app/Home.py
```

Open the local Streamlit URL (normally `http://localhost:8501`). For a CUDA
PyTorch build, follow the official PyTorch installation selector first, then
install this package. The default dependency resolver may install a platform
appropriate PyTorch build.

### Makefile

```bash
make install-dev
make run
make test
make lint
make benchmark
```

On Windows, use a GNU Make installation (for example, through winget, Chocolatey,
or MSYS2), or run the corresponding commands above directly.

### Docker

```bash
docker compose up --build
```

The CPU image exposes port `8501`; weights may be mounted under `weights/` and
benchmark artifacts are written beneath `results/`. `Dockerfile.gpu` provides a
GPU-oriented image build based on the installed host NVIDIA Container Toolkit
and a CUDA-enabled PyTorch runtime. The CPU image is the default Compose target.
To start the GPU profile, run `docker compose --profile gpu up --build yolo-realtime-detection-gpu`.

## Pages and usage

### Home

Use the landing page to choose the workflow. The sample demo placeholder path is
`docs/images/demo.gif`; replace it with a project-owned recording.

### Live Webcam

1. Select model and inference controls in the shared sidebar.
2. Start the `streamlit-webrtc` camera widget and grant browser camera access.
3. If camera negotiation fails, check browser permissions, HTTPS requirements
   for remote deployments, firewall/NAT configuration, and WebRTC ICE/TURN
   settings. A local camera is not opened by OpenCV.

### Video Upload

Upload an MP4, AVI, MOV, or MKV, then choose **Process video**. The app decodes
frames, reports progress, and provides annotated MP4 and detection CSV/JSON
downloads. For corrupt clips, re-encode to a browser-friendly H.264 MP4.

### Image Upload

Select one or multiple supported images. Each image is shown beside its
annotation; batch class counts and per-detection class/confidence/bounding-box
data are shown below.

### Stream URL

Supply a reachable RTSP URL or direct HTTP video endpoint and a maximum frame
count. The workflow is intentionally bounded; it is not a permanent relay.
Avoid placing credentials in screenshots or publicly shared benchmark files.
YouTube-style watch pages can be resolved with the optional extractor:

```bash
python -m pip install -e ".[youtube]"
```

Without that extra, the page displays an explicit install instruction. Direct
RTSP/HTTP URLs do not need the extra.

### Benchmark

Choose a local image directory or upload a video, select model sizes and formats,
then select run counts. Optionally provide a dataset YAML for validation.
Results are written to `results/benchmarks/<UTC timestamp>.csv` with a sibling
JSON configuration/environment snapshot. The application allows custom `.pt`
weights as an additional model choice.

### Command-line benchmark

```bash
python scripts/run_benchmark.py \
  --source data/samples \
  --models yolo26n.pt yolo26s.pt \
  --formats pytorch onnx \
  --warmup 5 \
  --runs 100 \
  --imgsz 640 \
  --output-dir results/benchmarks
```

ONNX export/inference requires the optional runtime:

```bash
python -m pip install -e ".[onnx]"
python scripts/export_onnx.py --weights yolo26n.pt --imgsz 640
```

For accuracy metrics, add `--dataset-yaml path/to/dataset.yaml`; Ultralytics
validates its configured validation split and reports `mAP50–95`.

#### Results table template

| Model | Format | Image size | Mean (ms) | P50 (ms) | P95 (ms) | FPS | Params (M) | GFLOPs | mAP50–95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| yolo26n | PyTorch | 640 | — | — | — | — | — | — | — |

Use the same hardware, input, confidence, IoU, image size, seed, warm-up count,
and timing count for comparisons. Interpret FPS as inverse mean single-frame
latency, not end-to-end video throughput. The exact timing boundary and artifact
fields are documented in the [protocol](docs/benchmark_protocol.md).

## Custom-model training

Prepare an Ultralytics-compatible dataset YAML (with valid train/val paths and
class names), then run:

```bash
python scripts/train_custom.py \
  --data path/to/dataset.yaml \
  --model yolo26n.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16 \
  --seed 42 \
  --name thesis-experiment
```

Training results are written to the Ultralytics `runs/train` project directory.
Use a custom `.pt` file with the sidebar uploader for inference. Track dataset
version, checkpoint hash, and training arguments separately for publication.

## Configuration

Defaults live in [`configs/default.yaml`](configs/default.yaml) and are validated
by the Pydantic settings models. Copy `.env.example` to `.env`; variables use the
`YOLO_RT_` prefix. Nested values use double underscores, for example
`YOLO_RT_INFERENCE__CONFIDENCE=0.4`. Do not commit `.env`, weights, private
stream URLs, or user data.

The browser webcam requires a secure context (localhost or HTTPS) and functional
WebRTC connectivity. In production, configure an appropriate TURN server if
clients are behind restrictive NAT/firewalls; the included public STUN server is
only a basic default.

## Tests and development

```bash
python -m pip install -e ".[dev]"
ruff check .
mypy src/yolo_rt scripts
pytest
```

Core tests do not download checkpoints or require a GPU. They validate the
`yolo26n.pt` detector interface through a deterministic model double and
synthetic NumPy frames; run an additional real-weight smoke test manually after
downloading model assets. Coverage is configured to fail below 70% for `src/`.
The GitHub workflow installs `requirements-ci.txt` and deliberately omits
PyTorch/Ultralytics weights, keeping the CPU test job small and deterministic.

## Project structure

```text
yolo-realtime-detection/
├── app/                    # Streamlit entry point, pages, shared UI components
├── configs/                # YAML defaults, rules, trackers, and edge profiles
├── data/samples/           # Optional local sample inputs
├── docs/                   # Architecture, MQTT API, deployment, and protocols
├── notebooks/              # Standalone and edge/cloud analysis notebooks
├── results/                # Generated benchmark artifacts (git-ignored)
├── scripts/                # Download, train, export, and benchmark CLIs
├── src/yolo_rt/            # Streamlit-independent inference and metrics core
├── services/               # MQTT ingest and FastAPI control-plane services
├── deploy/                 # Mosquitto, Grafana, and Linux edge service files
├── tests/                  # CPU-friendly unit tests
├── weights/                # Local checkpoints (git-ignored)
├── Dockerfile*
├── Makefile
├── pyproject.toml
└── requirements*.txt
```

## Research use / Citation

The repository includes [`CITATION.cff`](CITATION.cff). Once the repository is
published, add its canonical URL to the citation metadata and cite the software
version and benchmark manifest used in your experiment.

```bibtex
@software{yolo_realtime_detection,
  title = {YOLO Real-Time Detection},
  version = {0.1.0},
  year = {2026}
}
```

## License and Ultralytics notice

This repository is licensed under **AGPL-3.0-or-later**; see [`LICENSE`](LICENSE)
for the license identifier and official full-text URL. Ultralytics YOLO is also
distributed under AGPL-3.0 (with separate licensing options available from
Ultralytics). Review the applicable licenses and obligations for your intended
research, redistribution, or hosted/commercial deployment. This project is not
affiliated with or endorsed by Ultralytics.

## Roadmap

- Add production broker ACL provisioning and managed credential rotation.
- Add multi-process/shared rate limiting for horizontally scaled API deployments.
- Add calibrated cross-device energy attribution and more export-format profiles.
- Add repeat-run aggregation and bootstrap confidence intervals to IoT studies.
- Add configurable TURN settings and richer live fleet analytics.

## Acknowledgements

Built with Ultralytics, PyTorch, Streamlit, streamlit-webrtc, OpenCV, PyAV,
Plotly, and the open-source computer-vision community.
