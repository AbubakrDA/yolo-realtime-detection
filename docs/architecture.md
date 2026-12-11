# Architecture

The repository isolates reusable inference and experiment logic in `src/yolo_rt`.
The Streamlit application in `app/` owns user interaction and is the only layer
that imports Streamlit. The core library accepts NumPy frames and typed
configuration values, so it can also be used from scripts and tests.

```mermaid
flowchart LR
    subgraph Standalone["Standalone mode (MODE=standalone)"]
        Browser[Browser] -->|WebRTC frames| Live[Streamlit Live Webcam]
        Uploads[Image / video uploads] --> UI[Streamlit pages 1–5]
        URL[RTSP / HTTP source] --> UI
        UI --> Sidebar[Shared controls]
        Sidebar --> Detector[Detector]
        Live --> Processor[VideoProcessor]
        Processor --> Detector
        Detector --> Model[Ultralytics YOLO]
        Detector --> Results[Detection records]
        Results --> Annotator[OpenCV annotator]
        Results --> Export[CSV / JSON / MP4]
        Bench[Benchmark page / CLI] --> Runner[BenchmarkRunner]
        Runner --> Detector
        Runner --> Metrics[Latency / FPS / model stats]
        Metrics --> Artifacts[CSV + config and environment JSON]
    end
    subgraph IoT["Fleet mode (MODE=iot)"]
        Camera[USB / CSI / RTSP / ESP32-CAM] --> Edge[Async edge agent\nYOLO + tracking + rules]
        Edge -->|QoS 0 detections, QoS 1 events| MQTT[Mosquitto MQTT]
        Edge -->|heartbeat + last will| MQTT
        Edge -->|offline SQLite replay| MQTT
        MQTT --> Ingest[Ingest service]
        Ingest --> SQLite[(SQLite query index)]
        Ingest --> Influx[(InfluxDB 2.x)]
        SQLite --> API[FastAPI control plane]
        API --> Dashboard[Streamlit fleet pages 6–9]
        Influx --> Grafana[Grafana]
        Edge --> Alerts[Telegram / SMTP / webhook]
        Dashboard -->|config, model, rules, restart commands| API
        MQTT -->|command acknowledgements| Ingest
        API -->|MQTT commands| MQTT
        API[FastAPI + API key + rate limit] --> CloudYOLO[Optional cloud-offload YOLO]
    end
```

## Runtime boundaries

- `config.py` validates YAML defaults and `YOLO_RT_*` environment overrides.
- `Detector` lazily loads one model and serializes inference calls with a lock.
- `VideoProcessor` implements the frame `recv` protocol expected by
  `streamlit-webrtc`; webcam access never uses `cv2.VideoCapture`.
- `BenchmarkRunner` decodes local sources, performs warm-up, times inference,
  optionally evaluates a dataset YAML, and emits reproducibility metadata.
- UI page helpers cache model instances and translate uploaded data into core
  arrays/configuration. Core modules do not import Streamlit.
- IoT mode adds a durable edge event queue, retained device status, Pydantic
  message contracts, MQTT control topics, spatial rules, and a shared
  SQLite query index. InfluxDB stores long-term telemetry when configured.

## Threading

WebRTC calls `VideoProcessor.recv` on worker threads. Detector calls are guarded
by an `RLock` because Ultralytics predictors and persistent trackers are mutable.
The processor snapshots its current inference config under a lock before each
frame. Streamlit reruns do not recreate the cached detector for the same path.

The edge agent runs one asyncio camera worker per configured source. OpenCV reads
are moved to worker threads; each camera owns its own Detector/tracker state.
Paho MQTT callbacks only validate/dispatch command envelopes and do not call
Streamlit. The ingest service validates every incoming message before writing
SQLite and optional InfluxDB.

## Trust and deployment

Treat uploaded weights, dataset YAML files, video sources, and remote stream URLs
as untrusted inputs. Run the application with least privilege and avoid exposing
private camera credentials in shared URLs or benchmark manifests.
