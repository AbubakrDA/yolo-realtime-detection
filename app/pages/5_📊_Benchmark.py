"""Research benchmark page for timing, model sizes, formats, and accuracy."""

from pathlib import Path

import pandas as pd
import streamlit as st
from app.components.charts import render_pareto_chart
from app.components.sidebar import inference_controls
from app.components.ui_utils import MODEL_CHOICES, get_settings, persist_uploaded_weights

from yolo_rt.benchmark import BenchmarkRunner

st.set_page_config(page_title="Benchmark", page_icon="📊", layout="wide")
st.title("📊 Reproducible benchmark")
st.markdown(
    "Use the same source, image size, confidence, warm-up, and timed-run count for "
    "all comparisons. See [the benchmark protocol](../../docs/benchmark_protocol.md)."
)

base_config = inference_controls()
settings = get_settings()
custom_model = st.file_uploader(
    "Optional custom benchmark .pt weights", type=["pt"], key="benchmark_weights"
)
selected_models = st.multiselect(
    "Models to compare", MODEL_CHOICES, default=["yolo26n.pt", "yolo26s.pt"]
)
formats = st.multiselect("Export formats", ["pytorch", "onnx"], default=["pytorch"])
source_type = st.radio("Benchmark source", ["Image folder", "Video file"], horizontal=True)
source_upload = (
    st.file_uploader("Upload video file", type=["mp4", "avi", "mov", "mkv"])
    if source_type == "Video file"
    else None
)
image_folder = (
    st.text_input("Image folder path", value="data/samples")
    if source_type == "Image folder"
    else ""
)
dataset_yaml = st.text_input("Optional dataset YAML for mAP50–95 validation")
warmups = st.number_input(
    "Warm-up inferences", min_value=0, max_value=100, value=settings.benchmark.warmup_runs
)
timed_runs = st.number_input(
    "Timed inferences per model", min_value=1, max_value=10000, value=settings.benchmark.timed_runs
)

if st.button("Run benchmark", type="primary"):
    if not selected_models and custom_model is None:
        st.error("Select at least one model or upload custom weights.")
    elif not formats:
        st.error("Select at least one model format.")
    elif source_type == "Image folder" and not Path(image_folder).is_dir():
        st.error(f"Image folder does not exist: {image_folder}")
    elif source_type == "Video file" and source_upload is None:
        st.error("Upload a video file to benchmark.")
    else:
        if source_type == "Video file" and source_upload is not None:
            video_path = Path(".cache") / Path(source_upload.name).name
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video_path.write_bytes(source_upload.getvalue())
            source_path = video_path
        else:
            source_path = Path(image_folder)
        models = [*selected_models]
        if custom_model is not None:
            models.append(persist_uploaded_weights(custom_model))
        runner = BenchmarkRunner(
            warmup_runs=int(warmups),
            timed_runs=int(timed_runs),
            seed=settings.benchmark.seed,
        )
        results = []
        progress = st.progress(0.0)
        status = st.empty()
        runs = len(models) * len(formats)
        try:
            for index, (model_path, model_format) in enumerate(
                (model, model_format) for model in models for model_format in formats
            ):
                status.write(f"Benchmarking `{model_path}` as `{model_format}`")
                run_config = base_config.model_copy(update={"model_path": model_path})
                results.append(
                    runner.run(
                        model_path=model_path,
                        source=source_path,
                        config=run_config,
                        model_format=model_format,
                        dataset_yaml=dataset_yaml or None,
                    )
                )
                progress.progress((index + 1) / runs)
            config_snapshot = {
                "models": models,
                "formats": formats,
                "source": str(source_path),
                "warmup_runs": int(warmups),
                "timed_runs": int(timed_runs),
                "inference": base_config.model_dump(mode="json"),
                "dataset_yaml": dataset_yaml or None,
            }
            csv_path, metadata_path = runner.save(
                results, settings.benchmark.output_dir, config_snapshot
            )
            st.session_state["benchmark_results"] = results
            st.success(f"Saved `{csv_path}` and `{metadata_path}`")
        except Exception as error:
            st.error(f"Benchmark failed: {error}")

if "benchmark_results" in st.session_state:
    frame = pd.DataFrame(st.session_state["benchmark_results"])
    st.subheader("Benchmark results")
    st.dataframe(frame, use_container_width=True)
    render_pareto_chart(frame)
    st.download_button(
        "Download results CSV",
        frame.to_csv(index=False).encode("utf-8"),
        file_name="benchmark-results.csv",
        mime="text/csv",
    )
