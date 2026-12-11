# Architecture

The repository isolates reusable inference and experiment logic in `src/yolo_rt`.
The Streamlit application in `app/` owns user interaction and is the only layer
that imports Streamlit. The core library accepts NumPy frames and typed
configuration values, so it can also be used from scripts and tests.

```mermaid
flowchart LR
    Browser[Browser] -->|WebRTC frames| Live[Streamlit Live Webcam]
    Uploads[Image / video uploads] --> UI[Streamlit pages]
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

## Threading

WebRTC calls `VideoProcessor.recv` on worker threads. Detector calls are guarded
by an `RLock` because Ultralytics predictors and persistent trackers are mutable.
The processor snapshots its current inference config under a lock before each
frame. Streamlit reruns do not recreate the cached detector for the same path.

## Trust and deployment

Treat uploaded weights, dataset YAML files, video sources, and remote stream URLs
as untrusted inputs. Run the application with least privilege and avoid exposing
private camera credentials in shared URLs or benchmark manifests.
