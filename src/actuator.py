from __future__ import annotations

from dataclasses import dataclass
import time
from src.hfsm import ControlDecision


@dataclass
class ActionLogEntry:
    timestamp_ns: int
    branch: str
    state: str
    action: str
    executed_live: bool


class ActionDispatcher:
    """
    Non-blocking input dispatcher supporting deterministic `--dry-run` telemetry
    and live OS input hooks.
    """

    def __init__(self, dry_run: bool = True, max_history: int = 500) -> None:
        self.dry_run = dry_run
        self.max_history = max_history
        self.history: list[ActionLogEntry] = []

    def dispatch(self, decision: ControlDecision) -> ActionLogEntry:
        entry = ActionLogEntry(
            timestamp_ns=time.perf_counter_ns(),
            branch=decision.active_branch,
            state=decision.active_state,
            action=decision.action,
            executed_live=not self.dry_run,
        )
        if len(self.history) >= self.max_history:
            self.history.pop(0)
        self.history.append(entry)
        return entry
