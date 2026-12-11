"""WebRTC-compatible frame processor without Streamlit dependencies."""

from collections import deque
from threading import Lock, RLock
from time import perf_counter

import av
import numpy as np

from yolo_rt.annotator import annotate_frame
from yolo_rt.config import InferenceConfig
from yolo_rt.detector import Detection, Detector
from yolo_rt.metrics import FPSMeter
from yolo_rt.tracking import tracker_config_path


class VideoProcessor:
    """Process individual PyAV frames for streamlit-webrtc."""

    def __init__(self, detector: Detector, config: InferenceConfig) -> None:
        self.detector = detector
        self.config = config
        self._lock = RLock()
        self._recv_lock = Lock()
        self._fps = FPSMeter()
        self._latest_detections: list[Detection] = []
        self._fps_history: list[float] = []
        self._latest_latency_ms = 0.0
        self._frame_index = 0
        self._started_at = perf_counter()
        self._detection_history: deque[tuple[int, float, list[Detection], dict[int, str]]] = deque(
            maxlen=1000
        )

    def update_config(self, config: InferenceConfig) -> None:
        """Atomically replace inference settings while a stream is active."""
        with self._lock:
            self.config = config

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Infer on one incoming frame and return an annotated PyAV frame."""
        with self._recv_lock:
            return self._process_frame(frame)

    def _process_frame(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Process a frame while the caller owns the receive lock."""
        started = perf_counter()
        image = frame.to_ndarray(format="bgr24")
        with self._lock:
            config = self.config
        if config.tracking:
            detections = self.detector.track(
                image, config, tracker_path=tracker_config_path(config.tracker)
            )
        else:
            detections = self.detector.predict(image, config)
        latency_ms = (perf_counter() - started) * 1000
        fps = self._fps.update()
        names = self.detector.names
        with self._lock:
            self._latest_detections = detections
            self._latest_latency_ms = latency_ms
            self._fps_history.append(fps)
            self._fps_history = self._fps_history[-60:]
            self._detection_history.append(
                (self._frame_index, perf_counter() - self._started_at, detections, names)
            )
            self._frame_index += 1
        annotated = annotate_frame(image, detections, names, fps, latency_ms)
        output = av.VideoFrame.from_ndarray(np.ascontiguousarray(annotated), format="bgr24")
        output.pts = frame.pts
        if frame.time_base is not None:
            output.time_base = frame.time_base
        return output

    def analytics_snapshot(
        self,
    ) -> tuple[
        list[Detection],
        list[float],
        float,
        list[tuple[int, float, list[Detection], dict[int, str]]],
    ]:
        """Return a consistent copy of the most recent stream analytics."""
        with self._lock:
            return (
                list(self._latest_detections),
                list(self._fps_history),
                self._latest_latency_ms,
                list(self._detection_history),
            )
