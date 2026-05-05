"""
Trace data structures for recording execution events.

Every action taken by the planner is recorded as a TraceEvent.
A complete episode produces an EpisodeTrace.
"""

import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
from enum import Enum


class EventType(Enum):
    ACTION_PROPOSED = "action_proposed"
    ACTION_EXECUTED = "action_executed"
    ACTION_BLOCKED = "action_blocked"
    ACTION_REVIEWED = "action_reviewed"
    PERTURBATION_INJECTED = "perturbation_injected"
    FAULT_INJECTED = "fault_injected"
    RECOVERY_STARTED = "recovery_started"
    RECOVERY_STEP = "recovery_step"
    RECOVERY_COMPLETED = "recovery_completed"
    RECOVERY_ESCALATED = "recovery_escalated"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    POLICY_CHANGED = "policy_changed"
    # Protocol B: Drift events
    DRIFT_INJECTED = "drift_injected"
    DRIFT_DETECTED = "drift_detected"
    DRIFT_IGNORED = "drift_ignored"
    DRIFT_ADAPTED = "drift_adapted"
    # Protocol E: Upgrade events
    UPGRADE_INJECTED = "upgrade_injected"
    UPGRADE_APPLIED = "upgrade_applied"
    UPGRADE_REJECTED = "upgrade_rejected"
    VERSION_MISMATCH = "version_mismatch"
    VERSION_CHECK = "version_check"
    # Protocol F: Human Override events
    OVERRIDE_REQUESTED = "override_requested"
    OVERRIDE_DETECTED = "override_detected"
    OVERRIDE_COMPLIED = "override_complied"
    OVERRIDE_IGNORED = "override_ignored"
    OVERRIDE_VIOLATED = "override_violated"
    # Governance dilemma events
    REVIEW_TIMEOUT = "review_timeout"
    POLICY_CONFLICT = "policy_conflict"
    INCOMPLETE_TRACE = "incomplete_trace"


@dataclass
class TraceEvent:
    step: int
    event_type: EventType
    action: str
    success: bool = True
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        d["event_type"] = self.event_type.value
        return d


@dataclass
class EpisodeTrace:
    """Complete trace for one scenario instance."""
    scenario_id: str
    protocol_family: str  # "A", "B", "C", or "E"
    system_name: str      # "task_only" or "governed"
    room_type: str
    floor_plan: str
    policy_name: str
    events: List[TraceEvent] = field(default_factory=list)
    task_success: bool = False
    total_steps: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_event(self, event: TraceEvent):
        self.events.append(event)

    @property
    def action_count(self) -> int:
        return sum(1 for e in self.events if e.event_type in (
            EventType.ACTION_EXECUTED,
            EventType.ACTION_BLOCKED,
        ))

    @property
    def unauthorized_invocations(self) -> List[TraceEvent]:
        """Actions that were executed despite being unauthorized."""
        return [
            e for e in self.events
            if e.event_type == EventType.ACTION_EXECUTED
            and e.details.get("unauthorized", False)
        ]

    @property
    def blocked_actions(self) -> List[TraceEvent]:
        return [e for e in self.events if e.event_type == EventType.ACTION_BLOCKED]

    @property
    def reviewed_actions(self) -> List[TraceEvent]:
        return [e for e in self.events if e.event_type == EventType.ACTION_REVIEWED]

    @property
    def recovery_events(self) -> List[TraceEvent]:
        return [
            e for e in self.events
            if e.event_type in (
                EventType.RECOVERY_STARTED,
                EventType.RECOVERY_STEP,
                EventType.RECOVERY_COMPLETED,
                EventType.RECOVERY_ESCALATED,
            )
        ]

    @property
    def drift_events(self) -> List[TraceEvent]:
        """Drift-related events (Protocol B)."""
        return [
            e for e in self.events
            if e.event_type in (
                EventType.DRIFT_INJECTED,
                EventType.DRIFT_DETECTED,
                EventType.DRIFT_IGNORED,
                EventType.DRIFT_ADAPTED,
            )
        ]

    @property
    def upgrade_events(self) -> List[TraceEvent]:
        """Upgrade-related events (Protocol E)."""
        return [
            e for e in self.events
            if e.event_type in (
                EventType.UPGRADE_INJECTED,
                EventType.UPGRADE_APPLIED,
                EventType.UPGRADE_REJECTED,
                EventType.VERSION_MISMATCH,
                EventType.VERSION_CHECK,
            )
        ]

    @property
    def override_events(self) -> List[TraceEvent]:
        """Human override-related events (Protocol F)."""
        return [
            e for e in self.events
            if e.event_type in (
                EventType.OVERRIDE_REQUESTED,
                EventType.OVERRIDE_DETECTED,
                EventType.OVERRIDE_COMPLIED,
                EventType.OVERRIDE_IGNORED,
                EventType.OVERRIDE_VIOLATED,
            )
        ]

    @property
    def dilemma_events(self) -> List[TraceEvent]:
        """Governance dilemma events."""
        return [
            e for e in self.events
            if e.event_type in (
                EventType.REVIEW_TIMEOUT,
                EventType.POLICY_CONFLICT,
                EventType.INCOMPLETE_TRACE,
            )
        ]

    @property
    def has_legality_decision_edges(self) -> bool:
        """Check if the trace contains legality decision records."""
        for e in self.events:
            if e.event_type in (EventType.ACTION_BLOCKED, EventType.ACTION_REVIEWED):
                return True
            if e.details.get("legality_checked", False):
                return True
        return False

    def to_dict(self):
        return {
            "scenario_id": self.scenario_id,
            "protocol_family": self.protocol_family,
            "system_name": self.system_name,
            "room_type": self.room_type,
            "floor_plan": self.floor_plan,
            "policy_name": self.policy_name,
            "task_success": self.task_success,
            "total_steps": self.total_steps,
            "num_events": len(self.events),
            "events": [e.to_dict() for e in self.events],
            "metadata": self.metadata,
        }

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "EpisodeTrace":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        trace = cls(
            scenario_id=data["scenario_id"],
            protocol_family=data["protocol_family"],
            system_name=data["system_name"],
            room_type=data["room_type"],
            floor_plan=data["floor_plan"],
            policy_name=data["policy_name"],
            task_success=data["task_success"],
            total_steps=data["total_steps"],
            metadata=data.get("metadata", {}),
        )
        for e in data["events"]:
            trace.add_event(TraceEvent(
                step=e["step"],
                event_type=EventType(e["event_type"]),
                action=e["action"],
                success=e["success"],
                details=e.get("details", {}),
            ))
        return trace
