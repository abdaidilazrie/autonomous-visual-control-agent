from __future__ import annotations

from src.agent import ClosedLoopVisualAgent
from src.capture import SimulatedSceneSpec


def run_benchmark(n_ticks: int = 300) -> dict[str, float]:
    agent = ClosedLoopVisualAgent(dry_run=True, enable_easyocr=False)

    scenario_cycle = [
        SimulatedSceneSpec(ui_state="LOBBY"),
        SimulatedSceneSpec(ui_state="MISSION_SELECT", energy_count=140),
        SimulatedSceneSpec(ui_state="COMBAT_ACTIVE", hp_ratio=0.92, hazard_active=False, proc_buff_active=False),
        SimulatedSceneSpec(ui_state="COMBAT_ACTIVE", hp_ratio=0.88, hazard_active=False, proc_buff_active=True),
        SimulatedSceneSpec(ui_state="COMBAT_ACTIVE", hp_ratio=0.65, hazard_active=True, proc_buff_active=True),
        SimulatedSceneSpec(ui_state="ANOMALY_POPUP"),
        SimulatedSceneSpec(ui_state="REWARD_MODAL"),
    ]

    # Warm-up 15 ticks
    for i in range(15):
        agent.step(sim_spec=scenario_cycle[i % len(scenario_cycle)])
    agent.latencies_ms.clear()

    for i in range(n_ticks):
        agent.step(sim_spec=scenario_cycle[i % len(scenario_cycle)])

    summary = agent.summarize_latency()
    agent.close()

    print(f"=== Closed-Loop Visual Control Latency Benchmark ({n_ticks} ticks) ===")
    for k, v in summary.items():
        print(f"{k:22s}: {v}")
    return summary


if __name__ == "__main__":
    run_benchmark()
