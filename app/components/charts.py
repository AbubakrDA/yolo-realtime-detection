"""Plotly charts shared by live analytics and benchmark results."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_class_counts(counts: dict[str, int]) -> None:
    """Render an ordered class-count bar chart."""
    if not counts:
        st.info("No detections yet.")
        return
    frame = pd.DataFrame({"Class": list(counts), "Count": list(counts.values())})
    st.plotly_chart(
        px.bar(frame, x="Class", y="Count", title="Detections by class"), use_container_width=True
    )


def render_fps_history(values: list[float]) -> None:
    """Render a rolling FPS chart."""
    if not values:
        st.info("FPS history appears after frames are processed.")
        return
    figure = go.Figure()
    figure.add_trace(go.Scatter(y=values, mode="lines", name="FPS"))
    figure.update_layout(
        title="Rolling inference FPS", xaxis_title="Recent frame", yaxis_title="Frames / second"
    )
    st.plotly_chart(figure, use_container_width=True)


def render_pareto_chart(results: pd.DataFrame) -> None:
    """Render latency versus mAP with model-format labels."""
    required = {"mean_latency_ms", "map50_95", "model", "format"}
    if results.empty or not required.issubset(results.columns):
        st.info("Run benchmarks with a validation dataset to show the accuracy Pareto chart.")
        return
    plotted = results.dropna(subset=["map50_95", "mean_latency_ms"])
    if plotted.empty:
        st.info("No accuracy measurements are available.")
        return
    plotted = plotted.copy()
    plotted["Model / format"] = plotted["model"].astype(str) + " · " + plotted["format"].astype(str)
    figure = px.scatter(
        plotted,
        x="mean_latency_ms",
        y="map50_95",
        color="format",
        hover_name="Model / format",
        title="Latency–accuracy Pareto comparison",
        labels={"mean_latency_ms": "Mean latency (ms)", "map50_95": "mAP50–95"},
    )
    st.plotly_chart(figure, use_container_width=True)
