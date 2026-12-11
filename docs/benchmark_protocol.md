# Benchmark protocol

This protocol describes exactly what the built-in runner measures. Record any
deviation in the associated run notes before comparing results in a thesis.

## Input and execution

1. Use the same hardware, power mode, software environment, input source,
   image size, confidence, IoU, class filter, and maximum detections for every
   model/format in a comparison.
2. The source may be one supported image, a directory of supported images, or a
   decodable video. Directory images are traversed in lexicographic path order.
   Video frames are decoded sequentially. The runner retains at most 32 source
   frames to bound memory, then cycles those frames in order if the run count is
   larger.
3. Set a fixed integer seed. The runner seeds Python, NumPy, and available
   PyTorch RNGs and requests deterministic cuDNN behavior.
4. Load the selected model once. Execute `warmup_runs` on the first input frame;
   these calls are excluded from reported timing.
5. Execute exactly `timed_runs` predictions, cycling through retained frames in
   order. Each measured interval surrounds `Detector.predict`, including
   Ultralytics preprocessing, model execution, and result postprocessing.
   Source decoding, annotation, file writing, and model initialization are
   excluded.
6. Report arithmetic mean, NumPy p50 and p95 percentiles, minimum, maximum, and
   throughput as `1000 / mean_latency_ms`. This throughput is inverse mean
   single-frame latency, not end-to-end video throughput.
7. For ONNX, export the checkpoint before timing when the provided model path is
   not already `.onnx`. ONNX execution requires `onnxruntime`; install the
   optional dependency set.
8. If a dataset YAML is supplied, call Ultralytics `model.val()` after timing
   and record its `box.map` mAP50–95 result. Validation time is not included in
   the latency statistics.

## Reproducibility artifacts

Each invocation writes:

- A timestamped CSV with one row per model/format experiment, raw settings, and
  summary metrics.
- A sibling JSON file with the full run configuration, Python/platform details,
  package versions, accelerator name, CUDA runtime, and Git commit when available.

Keep the input dataset, YAML, and weights revision under separate archival or
institutional controls; the application intentionally does not copy large
datasets or model weights into result folders.

## Reporting table template

| Model | Format | Image size | Mean (ms) | P50 (ms) | P95 (ms) | FPS | Params (M) | GFLOPs | mAP50–95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| yolo26n | PyTorch | 640 | — | — | — | — | — | — | — |

Report GPU/CPU model, memory, OS, Python/package versions, dataset split,
benchmark seed, warm-up count, timed-run count, and any thermal/power settings
alongside the table.

## Edge-to-cloud / IoT experiment extensions

The IoT ingest service records the capture timestamp supplied by the device and
the UTC time at MQTT receipt. End-to-end latency is
`max(0, received_at - capture_timestamp)`; include clock synchronization
uncertainty when interpreting results. Inference start/end timestamps are
recorded separately so edge model time can be distinguished from network and
broker delay.

Each detection envelope's UTF-8 JSON byte length is the metadata bandwidth
sample. The raw-streaming comparison is an uncompressed BGR24 frame baseline
(`width × height × 3` bytes) at the same observed frame interval. Report both
bytes/frame and bytes/second; MQTT framing, TCP/TLS overhead, and video codec
compression are not included in this baseline. The ingest service writes these
measurements to `results/iot/research.csv`.

On Jetson, a recent `tegrastats` average board power reading is multiplied by
measured inference duration to estimate joules/inference. It is an aggregate
power estimate, not a sensor rail isolation or energy attribution. On other
devices, import timestamped INA219/USB-meter CSV files with
`python scripts/import_power.py path/to/power.csv`; it validates the timestamp
column and preserves source rows in a sibling result file. Keep original
sampling interval, units, and calibration details with the experiment.
Missing energy data remains null rather than being reported as zero.

Compare these modes with the same model, source, image size, and timing protocol:

- **edge-only:** capture, infer, run rules, and send metadata/events from the device.
- **cloud-offload:** JPEG frames are sent to `/predict`; response timing includes
  upload, API inference, and response transfer.
- **hybrid:** always infer locally and offload when maximum local confidence is
  below `hybrid_confidence_threshold`.

Archive `configs/edge.yaml`, model/dataset hashes, clock-sync notes, network
conditions, device profile, and `results/iot/research.csv` with each thesis run.
