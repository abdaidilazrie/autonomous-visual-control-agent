from __future__ import annotations

import time
import numpy as np

from src.actuator import ActionDispatcher
from src.capture import ScreenCapture, SimulatedSceneSpec
from src.hfsm import ControlDecision, HierarchicalStateMachine
from src.perception import PerceptionResult, VisualPerceptionEngine


class ClosedLoopVisualAgent:
    """
    End-to-end closed-loop visual perception and control agent orchestrating:
      Capture -> OpenCV ROIs -> ONNX Runtime -> Async OCR Poll -> HFSM -> Action Dispatch
    """

    def __init__(self, dry_run: bool = True, enable_easyocr: bool = False) -> None:
        self.capture = ScreenCapture(dry_run=dry_run)
        self.perception = VisualPerceptionEngine(enable_easyocr=enable_easyocr)
        self.hfsm = HierarchicalStateMachine(watchdog_timeout_sec=15.0)
        self.actuator = ActionDispatcher(dry_run=dry_run)
        self.latencies_ms: list[dict[str, float]] = []

    def step(
        self, sim_spec: SimulatedSceneSpec | None = None
    ) -> tuple[PerceptionResult, ControlDecision, dict[str, float]]:
        t0 = time.perf_counter_ns()
        frame = self.capture.grab(sim_spec=sim_spec)
        t1 = time.perf_counter_ns()

        perc = self.perception.process_frame(frame)
        t2 = time.perf_counter_ns()

        decision = self.hfsm.tick(perc)
        self.actuator.dispatch(decision)
        t3 = time.perf_counter_ns()

        timing = {
            "capture_ms": (t1 - t0) / 1e6,
            "opencv_ms": perc.opencv_ms,
            "onnx_ms": perc.onnx_ms,
            "hfsm_act_ms": (t3 - t2) / 1e6,
            "total_loop_ms": (t3 - t0) / 1e6,
        }
        self.latencies_ms.append(timing)
        return perc, decision, timing

    def summarize_latency(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {}
        totals = np.array([x["total_loop_ms"] for x in self.latencies_ms], dtype=np.float64)
        cap = np.array([x["capture_ms"] for x in self.latencies_ms], dtype=np.float64)
        cv_t = np.array([x["opencv_ms"] for x in self.latencies_ms], dtype=np.float64)
        onnx_t = np.array([x["onnx_ms"] for x in self.latencies_ms], dtype=np.float64)
        hfsm_t = np.array([x["hfsm_act_ms"] for x in self.latencies_ms], dtype=np.float64)

        p50 = float(np.percentile(totals, 50))
        p95 = float(np.percentile(totals, 95))
        p99 = float(np.percentile(totals, 99))

        return {
            "ticks": float(len(totals)),
            "mean_capture_ms": round(float(np.mean(cap)), 3),
            "mean_opencv_ms": round(float(np.mean(cv_t)), 3),
            "mean_onnx_ms": round(float(np.mean(onnx_t)), 3),
            "mean_hfsm_act_ms": round(float(np.mean(hfsm_t)), 3),
            "p50_total_ms": round(p50, 3),
            "p95_total_ms": round(p95, 3),
            "p99_total_ms": round(p99, 3),
            "effective_hz": round(1000.0 / max(p50, 1e-6), 1),
        }

    def close(self) -> None:
        self.perception.shutdown()
