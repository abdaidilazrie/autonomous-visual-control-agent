import time

from src.capture import SimulatedSceneSpec, SyntheticEnvironmentSimulator
from src.perception import AsyncOCRWorker, UI_STATES, VisualPerceptionEngine


def test_onnx_classifier_and_opencv_rois():
    sim = SyntheticEnvironmentSimulator()
    engine = VisualPerceptionEngine(enable_easyocr=False)

    try:
        # 1. Verify ONNX classifier accuracy across all 5 macro GUI states
        for expected_state in UI_STATES:
            frame = sim.render(SimulatedSceneSpec(ui_state=expected_state))
            res = engine.process_frame(frame)
            assert res.ui_state == expected_state
            assert res.state_confidence > 0.70

        # 2. Verify OpenCV HP bar, proc buff, and AoE hazard detection
        combat_safe = sim.render(
            SimulatedSceneSpec(
                ui_state="COMBAT_ACTIVE",
                hp_ratio=0.80,
                hazard_active=False,
                proc_buff_active=True,
            )
        )
        res_safe = engine.process_frame(combat_safe)
        assert 0.75 <= res_safe.hp_ratio <= 0.85
        assert res_safe.proc_buff_active is True
        assert res_safe.hazard_detected is False

        combat_danger = sim.render(
            SimulatedSceneSpec(
                ui_state="COMBAT_ACTIVE",
                hp_ratio=0.22,
                hazard_active=True,
                proc_buff_active=False,
            )
        )
        res_danger = engine.process_frame(combat_danger)
        assert res_danger.hp_ratio < 0.30
        assert res_danger.hazard_detected is True
        assert res_danger.proc_buff_active is False
    finally:
        engine.shutdown()


def test_async_ocr_worker_non_blocking_drop_oldest():
    sim = SyntheticEnvironmentSimulator()
    worker = AsyncOCRWorker(enable_easyocr=False)
    try:
        def slow_extract(frame):
            time.sleep(0.06)
            return f"SLOW_OCR_{int(frame[0, 0, 0])}"

        worker._extract_text = slow_extract  # type: ignore[method-assign]

        t0 = time.perf_counter()
        for idx in range(5):
            frame = sim.render(SimulatedSceneSpec(ui_state="MISSION_SELECT", energy_count=100 + idx))
            frame[0, 0, 0] = idx
            worker.submit_frame(frame)
        submit_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert submit_elapsed_ms < 10.0

        time.sleep(0.20)
        text, age_ms = worker.get_latest()
        assert text.startswith("SLOW_OCR_")
        assert age_ms >= 0.0
    finally:
        worker.stop()

