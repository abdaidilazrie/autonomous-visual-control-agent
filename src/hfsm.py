from __future__ import annotations

from dataclasses import dataclass
import time
from src.perception import PerceptionResult


@dataclass
class ControlDecision:
    active_branch: str
    active_state: str
    action: str
    reason: str


class HierarchicalStateMachine:
    """
    Three-tier fault-tolerant Hierarchical Finite State Machine (HFSM):
      - Tier 0: Global Anomaly & Watchdog Timeout Recovery (Preemptive Interrupt)
      - Tier 1: Combat Control Sub-HFSM (HazardAvoidance P1 <-> SkillRotation P2)
      - Tier 2: Macro Workflow Navigation Sub-HFSM (Lobby -> MissionSelect -> RewardClaim)
    """

    def __init__(self, watchdog_timeout_sec: float = 15.0) -> None:
        self.watchdog_timeout_sec = watchdog_timeout_sec
        self.current_branch: str = "WorkflowNavigationHFSM"
        self.current_state: str = "LobbyIdleState"
        self._state_entered_at: float = time.monotonic()
        self._rotation_step: int = 0
        self.recovery_count: int = 0

    def _transition(self, branch: str, state: str, now: float) -> None:
        if branch != self.current_branch or state != self.current_state:
            self.current_branch = branch
            self.current_state = state
            self._state_entered_at = now

    def tick(self, perception: PerceptionResult, now: float | None = None) -> ControlDecision:
        ts = time.monotonic() if now is None else now
        dwell_sec = ts - self._state_entered_at

        # --- TIER 0: GLOBAL ANOMALY & WATCHDOG INTERRUPT ---
        if perception.ui_state == "ANOMALY_POPUP":
            if self.current_state != "AnomalyRecoveryState":
                self.recovery_count += 1
            self._transition("GlobalRecoveryHFSM", "AnomalyRecoveryState", ts)
            return ControlDecision(
                active_branch=self.current_branch,
                active_state=self.current_state,
                action="CLICK_DISMISS_MODAL",
                reason="Unexpected network/system modal intercepted by Tier-0 guard.",
            )

        if dwell_sec > self.watchdog_timeout_sec and perception.ui_state != "COMBAT_ACTIVE":
            self.recovery_count += 1
            self._transition("GlobalRecoveryHFSM", "WatchdogResetState", ts)
            return ControlDecision(
                active_branch=self.current_branch,
                active_state=self.current_state,
                action="PRESS_ESCAPE_RESET",
                reason=f"State dwell exceeded {self.watchdog_timeout_sec:.1f}s watchdog threshold.",
            )

        # --- TIER 1: REACTIVE COMBAT SUB-HFSM ---
        if perception.ui_state == "COMBAT_ACTIVE":
            # Priority 1: Hazard avoidance / low-HP defensive dash
            if perception.hazard_detected or perception.hp_ratio < 0.30:
                self._transition("CombatControlHFSM", "HazardAvoidanceState", ts)
                reason = (
                    "Telegraphed AoE hazard detected in player proximity."
                    if perception.hazard_detected
                    else f"Critical HP ratio ({perception.hp_ratio:.2f} < 0.30)."
                )
                return ControlDecision(
                    active_branch=self.current_branch,
                    active_state=self.current_state,
                    action="DODGE_DASH_EVADE",
                    reason=reason,
                )

            # Priority 2: Deterministic skill-cancel rotation
            self._transition("CombatControlHFSM", "SkillRotationState", ts)
            if perception.proc_buff_active:
                burst_seq = ["SKILL_3_CANCEL", "SKILL_4_CANCEL", "SKILL_5_ULTIMATE"]
                action = burst_seq[self._rotation_step % len(burst_seq)]
                self._rotation_step += 1
                return ControlDecision(
                    active_branch=self.current_branch,
                    active_state=self.current_state,
                    action=action,
                    reason="Custom-gear damage proc active; executing cancel burst.",
                )

            filler_seq = ["SKILL_1_FILLER", "SKILL_2_FILLER"]
            action = filler_seq[self._rotation_step % len(filler_seq)]
            self._rotation_step += 1
            return ControlDecision(
                active_branch=self.current_branch,
                active_state=self.current_state,
                action=action,
                reason="Standard combat filler rotation.",
            )

        # --- TIER 2: MACRO WORKFLOW NAVIGATION SUB-HFSM ---
        if perception.ui_state == "LOBBY":
            self._transition("WorkflowNavigationHFSM", "LobbyIdleState", ts)
            return ControlDecision(
                active_branch=self.current_branch,
                active_state=self.current_state,
                action="CLICK_MISSION_HUB",
                reason="Navigating from Lobby to Mission Select.",
            )

        if perception.ui_state == "MISSION_SELECT":
            self._transition("WorkflowNavigationHFSM", "MissionSelectState", ts)
            return ControlDecision(
                active_branch=self.current_branch,
                active_state=self.current_state,
                action="CLICK_START_STAGE",
                reason=f"Launching stage (latest async OCR='{perception.ocr_text}').",
            )

        if perception.ui_state == "REWARD_MODAL":
            self._transition("WorkflowNavigationHFSM", "RewardClaimState", ts)
            return ControlDecision(
                active_branch=self.current_branch,
                active_state=self.current_state,
                action="CLICK_CLAIM_REWARDS",
                reason="Collecting stage rewards and cycling workflow.",
            )

        self._transition("WorkflowNavigationHFSM", "IdleFallbackState", ts)
        return ControlDecision(
            active_branch=self.current_branch,
            active_state=self.current_state,
            action="NOOP_WAIT",
            reason="Awaiting deterministic screen transition.",
        )
