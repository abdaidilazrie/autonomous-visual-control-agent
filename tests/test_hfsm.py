from src.actuator import ActionDispatcher
from src.hfsm import HierarchicalStateMachine
from src.perception import PerceptionResult


def _make_perc(
    ui_state: str = "COMBAT_ACTIVE",
    hp_ratio: float = 0.90,
    hazard_detected: bool = False,
    proc_buff_active: bool = False,
) -> PerceptionResult:
    return PerceptionResult(
        ui_state=ui_state,
        state_confidence=0.99,
        hp_ratio=hp_ratio,
        hazard_detected=hazard_detected,
        proc_buff_active=proc_buff_active,
        ocr_text="ENERGY 120",
        ocr_age_ms=5.0,
        opencv_ms=0.5,
        onnx_ms=0.8,
    )


def test_hfsm_priority_interrupts_and_transitions():
    hfsm = HierarchicalStateMachine(watchdog_timeout_sec=10.0)

    # 1. Macro navigation
    d_lobby = hfsm.tick(_make_perc(ui_state="LOBBY"), now=1.0)
    assert d_lobby.active_branch == "WorkflowNavigationHFSM"
    assert d_lobby.action == "CLICK_MISSION_HUB"

    # 2. Combat proc burst rotation
    d_burst = hfsm.tick(_make_perc(ui_state="COMBAT_ACTIVE", proc_buff_active=True), now=2.0)
    assert d_burst.active_branch == "CombatControlHFSM"
    assert d_burst.active_state == "SkillRotationState"
    assert d_burst.action == "SKILL_3_CANCEL"

    # 3. Hazard avoidance preempts skill rotation
    d_dodge = hfsm.tick(_make_perc(ui_state="COMBAT_ACTIVE", hazard_detected=True, proc_buff_active=True), now=2.1)
    assert d_dodge.active_state == "HazardAvoidanceState"
    assert d_dodge.action == "DODGE_DASH_EVADE"

    # 4. Global anomaly popup preempts combat immediately
    d_anomaly = hfsm.tick(_make_perc(ui_state="ANOMALY_POPUP"), now=2.2)
    assert d_anomaly.active_branch == "GlobalRecoveryHFSM"
    assert d_anomaly.active_state == "AnomalyRecoveryState"
    assert d_anomaly.action == "CLICK_DISMISS_MODAL"
    assert hfsm.recovery_count == 1


def test_hfsm_watchdog_low_hp_and_navigation_cycle():
    hfsm = HierarchicalStateMachine(watchdog_timeout_sec=5.0)

    # Low HP triggers defensive evade even without AoE hazard
    d_low_hp = hfsm.tick(_make_perc(ui_state="COMBAT_ACTIVE", hp_ratio=0.25, hazard_detected=False), now=1.0)
    assert d_low_hp.active_state == "HazardAvoidanceState"
    assert d_low_hp.action == "DODGE_DASH_EVADE"

    # Filler rotation cycles deterministically when proc buff is inactive
    d_fill1 = hfsm.tick(_make_perc(ui_state="COMBAT_ACTIVE", hp_ratio=0.90, proc_buff_active=False), now=1.1)
    d_fill2 = hfsm.tick(_make_perc(ui_state="COMBAT_ACTIVE", hp_ratio=0.90, proc_buff_active=False), now=1.2)
    assert (d_fill1.action, d_fill2.action) == ("SKILL_1_FILLER", "SKILL_2_FILLER")

    # Mission select & reward modal transitions
    d_mission = hfsm.tick(_make_perc(ui_state="MISSION_SELECT"), now=2.0)
    assert d_mission.active_state == "MissionSelectState"
    assert d_mission.action == "CLICK_START_STAGE"

    d_reward = hfsm.tick(_make_perc(ui_state="REWARD_MODAL"), now=3.0)
    assert d_reward.active_state == "RewardClaimState"
    assert d_reward.action == "CLICK_CLAIM_REWARDS"

    # Watchdog triggers when dwelling beyond timeout in non-combat state
    d_watchdog = hfsm.tick(_make_perc(ui_state="REWARD_MODAL"), now=9.0)
    assert d_watchdog.active_branch == "GlobalRecoveryHFSM"
    assert d_watchdog.active_state == "WatchdogResetState"
    assert d_watchdog.action == "PRESS_ESCAPE_RESET"
    assert hfsm.recovery_count == 1


def test_actuator_dry_run_history_cap():
    hfsm = HierarchicalStateMachine()
    dispatcher = ActionDispatcher(dry_run=True, max_history=3)
    for i in range(5):
        decision = hfsm.tick(_make_perc(ui_state="LOBBY"), now=float(i))
        entry = dispatcher.dispatch(decision)
        assert entry.executed_live is False

    assert len(dispatcher.history) == 3

