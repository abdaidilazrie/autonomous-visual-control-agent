# Autonomous Real-Time Visual Control Agent (Computer Vision & HFSM)

A low-latency closed-loop visual perception and GUI control system combining **OpenCV**, **ONNX Runtime**, asynchronous **EasyOCR**, and a fault-tolerant **Hierarchical Finite State Machine (HFSM)** engineered to maintain a sub-20ms (`> 50 Hz`) decision budget.

## Key Capabilities

* **Dual-Rate Perception Pipeline:** Separates fast synchronous perception (`OpenCV` HSV/ROI parsers + `ONNX Runtime` neural UI-state classifier running every tick in `< 5 ms`) from an asynchronous `EasyOCR` daemon worker thread (`maxsize=1` drop-oldest buffer) so slow OCR inference never stalls real-time control.
* **Fault-Tolerant Hierarchical Finite State Machine (HFSM):** Organizes control into three priority tiers:
  * **Tier 0 (`GlobalRecoveryHFSM`):** Preemptive modal dismissal (`ANOMALY_POPUP`) and dwell-time watchdog reset.
  * **Tier 1 (`CombatControlHFSM`):** Real-time AoE hazard avoidance (`DODGE_DASH_EVADE`) preempting deterministic skill-cancel rotations (`SKILL_3 -> SKILL_4 -> SKILL_5`).
  * **Tier 2 (`WorkflowNavigationHFSM`):** End-to-end stage progression (`LobbyIdle -> MissionSelect -> RewardClaim`).
* **Deterministic Offline Simulator & Profiler:** Includes a `640x360` multi-stage GUI/combat environment renderer (`--dry-run`) and nanosecond stage-by-stage latency telemetry (`p50`, `p95`, `p99`).

## State Machine Architecture

```mermaid
flowchart LR
    subgraph T2["Tier 2: WorkflowNavigationHFSM"]
        direction TB
        Lobby["LobbyIdleState"] -->|"CLICK_MISSION_HUB"| Mission["MissionSelectState"]
        Mission -->|"Stage Complete"| Reward["RewardClaimState"]
        Reward -->|"CLICK_CLAIM_REWARDS"| Lobby
    end

    subgraph T1["Tier 1: CombatControlHFSM"]
        direction TB
        Skill["SkillRotationState<br/>(SKILL_3 -> SKILL_4 -> SKILL_5)"] <-->|"AoE Hazard OR HP < 30% / Safe"| Evade["HazardAvoidanceState<br/>(DODGE_DASH_EVADE)"]
    end

    subgraph T0["Tier 0: GlobalRecoveryHFSM (Preemptive)"]
        direction TB
        Rec["AnomalyRecoveryState /<br/>WatchdogResetState"]
    end

    T2 -->|"ONNX == COMBAT_ACTIVE"| T1
    T1 -->|"ONNX == REWARD_MODAL"| T2
    T2 -->|"ANOMALY_POPUP / Watchdog"| T0
    T1 -->|"ANOMALY_POPUP / Watchdog"| T0
    T0 -->|"Modal Dismissed / Reset"| T2
```

## Project Structure

```text
autonomous-visual-control-agent/
├── models/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── capture.py           # mss screen grabber + 640x360 synthetic environment simulator
│   ├── perception.py        # ONNX Runtime classifier + OpenCV ROI parsers + async EasyOCR worker
│   ├── hfsm.py              # 3-tier priority Hierarchical Finite State Machine & watchdog
│   ├── actuator.py          # Non-blocking action dispatcher with --dry-run telemetry log
│   └── agent.py             # Closed-loop orchestrator & stage-by-stage latency profiler
├── scripts/
│   ├── build_onnx_model.py  # Exports & verifies ONNX UI-state classifier
│   └── benchmark_loop.py    # 300-tick closed-loop latency profiler
├── tests/
│   ├── __init__.py
│   ├── test_perception.py
│   ├── test_hfsm.py
│   └── test_latency.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Build and verify the ONNX Runtime UI-state classifier
python -m scripts.build_onnx_model

# 2. Run unit and sub-20ms latency tests
pytest -v

# 3. Run 300-tick closed-loop latency profiler
python -m scripts.benchmark_loop
```

## Benchmarks & Verification

Verified locally on Windows (`Python 3.14.6`, `CPUExecutionProvider`, `--dry-run` `640x360` synthetic environment) with **6/6 unit tests passing** (`pytest -v`) and **300 measured ticks** (after 15 warm-up ticks):

| Metric | Measured Value |
| :--- | :--- |
| `ticks` | `300.0` |
| `mean_capture_ms` | `0.907 ms` |
| `mean_opencv_ms` | `0.109 ms` |
| `mean_onnx_ms` | `0.554 ms` |
| `mean_hfsm_act_ms` | `0.003 ms` |
| `p50_total_ms` | `1.57 ms` |
| `p95_total_ms` | `1.681 ms` |
| `p99_total_ms` | `1.942 ms` |
| `effective_hz` | `636.9 Hz` |