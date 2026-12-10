from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import threading
import time
import cv2
import numpy as np

try:
    import onnxruntime as ort

    HAS_ONNXRUNTIME = True
except ImportError:
    ort = None
    HAS_ONNXRUNTIME = False

try:
    import easyocr

    HAS_EASYOCR = True
except ImportError:
    easyocr = None
    HAS_EASYOCR = False


UI_STATES = [
    "LOBBY",
    "MISSION_SELECT",
    "COMBAT_ACTIVE",
    "REWARD_MODAL",
    "ANOMALY_POPUP",
]

DEFAULT_ONNX_PATH = Path(__file__).resolve().parent.parent / "models" / "ui_state_classifier.onnx"


@dataclass
class PerceptionResult:
    ui_state: str
    state_confidence: float
    hp_ratio: float
    hazard_detected: bool
    proc_buff_active: bool
    ocr_text: str
    ocr_age_ms: float
    opencv_ms: float
    onnx_ms: float


class ONNXStateClassifier:
    """
    Low-latency ONNX Runtime neural classifier mapping downsampled 16x16x3 RGB frames
    to macro GUI states in < 2 ms on CPUExecutionProvider.
    """

    def __init__(self, model_path: Path | str = DEFAULT_ONNX_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            from scripts.build_onnx_model import build_and_save_onnx_model

            build_and_save_onnx_model(self.model_path)

        if not HAS_ONNXRUNTIME:
            raise RuntimeError("onnxruntime is required for ONNXStateClassifier.")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, bgr_frame: np.ndarray) -> tuple[str, float]:
        small = cv2.resize(bgr_frame, (16, 16), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        flat = rgb.reshape(1, -1)

        probs = self.session.run(None, {self.input_name: flat})[0][0]
        idx = int(np.argmax(probs))
        return UI_STATES[idx], float(probs[idx])


class AsyncOCRWorker:
    """
    Non-blocking background OCR worker thread using EasyOCR (when installed)
    with a drop-oldest single-slot queue so slow OCR never stalls the <20ms control loop.
    """

    def __init__(self, enable_easyocr: bool = False) -> None:
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest_text: str = "ENERGY 120"
        self._last_update_ns: int = time.perf_counter_ns()
        self._stop_event = threading.Event()
        self._enable_easyocr = enable_easyocr and HAS_EASYOCR
        self._reader = None

        self._thread = threading.Thread(target=self._run_loop, name="AsyncEasyOCRWorker", daemon=True)
        self._thread.start()

    def submit_frame(self, bgr_frame: np.ndarray) -> None:
        """Push latest frame without blocking; drops stale unprocessed frame if busy."""
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(bgr_frame)
        except queue.Full:
            pass

    def get_latest(self) -> tuple[str, float]:
        with self._lock:
            age_ms = (time.perf_counter_ns() - self._last_update_ns) / 1e6
            return self._latest_text, age_ms

    def _extract_text(self, bgr_frame: np.ndarray) -> str:
        # Crop top HUD status banner: y=[8, 48], x=[16, 628]
        crop = bgr_frame[8:48, 16:628]
        if self._enable_easyocr:
            if self._reader is None:
                self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            results = self._reader.readtext(crop, detail=0)
            return " ".join(results).strip() or self._latest_text

        # Lightweight deterministic pixel-density readout when EasyOCR weights are disabled
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        active_px = int(np.count_nonzero(gray > 180))
        return f"HUD_TOKENS:{active_px}"

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue

            text = self._extract_text(frame)
            with self._lock:
                self._latest_text = text
                self._last_update_ns = time.perf_counter_ns()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=1.0)


class VisualPerceptionEngine:
    """
    Unified dual-rate perception pipeline:
      - Fast synchronous OpenCV ROI parsers + ONNX Runtime classifier (< 5 ms)
      - Asynchronous background EasyOCR worker
    """

    def __init__(
        self,
        onnx_model_path: Path | str = DEFAULT_ONNX_PATH,
        enable_easyocr: bool = False,
    ) -> None:
        self.classifier = ONNXStateClassifier(model_path=onnx_model_path)
        self.ocr_worker = AsyncOCRWorker(enable_easyocr=enable_easyocr)

    @staticmethod
    def parse_opencv_rois(bgr_frame: np.ndarray) -> tuple[float, bool, bool]:
        # 1. HP bar ROI: y=[18, 36], x=[20, 220]
        hp_roi = bgr_frame[18:36, 20:220]
        hp_hsv = cv2.cvtColor(hp_roi, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hp_hsv, (35, 100, 100), (85, 255, 255))
        hp_ratio = float(np.count_nonzero(green_mask)) / float(green_mask.size)

        # 2. Custom-gear proc buff icon ROI: y=[14, 46], x=[240, 276]
        proc_roi = bgr_frame[14:46, 240:276]
        proc_hsv = cv2.cvtColor(proc_roi, cv2.COLOR_BGR2HSV)
        gold_mask = cv2.inRange(proc_hsv, (18, 130, 150), (38, 255, 255))
        proc_active = (float(np.count_nonzero(gold_mask)) / float(gold_mask.size)) > 0.35

        # 3. Player proximity AoE hazard ROI: y=[130, 250], x=[260, 380]
        danger_roi = bgr_frame[130:250, 260:380]
        danger_hsv = cv2.cvtColor(danger_roi, cv2.COLOR_BGR2HSV)
        # Magenta / crimson telegraphed danger zone in OpenCV HSV (Hue 140..179 or 0..10)
        mask_hi = cv2.inRange(danger_hsv, (140, 120, 120), (179, 255, 255))
        mask_lo = cv2.inRange(danger_hsv, (0, 120, 120), (10, 255, 255))
        hazard_ratio = float(np.count_nonzero(mask_hi | mask_lo)) / float(mask_hi.size)
        hazard_detected = hazard_ratio > 0.12

        return hp_ratio, hazard_detected, proc_active

    def process_frame(self, bgr_frame: np.ndarray) -> PerceptionResult:
        # Submit frame asynchronously to OCR worker (non-blocking)
        self.ocr_worker.submit_frame(bgr_frame)

        t0 = time.perf_counter_ns()
        hp_ratio, hazard_detected, proc_active = self.parse_opencv_rois(bgr_frame)
        t1 = time.perf_counter_ns()
        ui_state, conf = self.classifier.predict(bgr_frame)
        t2 = time.perf_counter_ns()

        ocr_text, ocr_age_ms = self.ocr_worker.get_latest()

        return PerceptionResult(
            ui_state=ui_state,
            state_confidence=conf,
            hp_ratio=hp_ratio,
            hazard_detected=hazard_detected,
            proc_buff_active=proc_active,
            ocr_text=ocr_text,
            ocr_age_ms=ocr_age_ms,
            opencv_ms=(t1 - t0) / 1e6,
            onnx_ms=(t2 - t1) / 1e6,
        )

    def shutdown(self) -> None:
        self.ocr_worker.stop()
