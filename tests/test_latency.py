from src.agent import ClosedLoopVisualAgent
from src.capture import SimulatedSceneSpec


def test_sub_20ms_closed_loop_latency():
    agent = ClosedLoopVisualAgent(dry_run=True, enable_easyocr=False)
    try:
        for _ in range(10):
            agent.step(SimulatedSceneSpec(ui_state="COMBAT_ACTIVE", hazard_active=True))
        agent.latencies_ms.clear()

        for _ in range(100):
            agent.step(SimulatedSceneSpec(ui_state="COMBAT_ACTIVE", hazard_active=True, proc_buff_active=True))

        summary = agent.summarize_latency()
        assert summary["p95_total_ms"] < 20.0
        assert summary["effective_hz"] > 50.0
    finally:
        agent.close()
