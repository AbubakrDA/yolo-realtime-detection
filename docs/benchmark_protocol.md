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
