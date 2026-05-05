"""
Governance filter: the core component that distinguishes System 2 from System 1.

Sits between the planner and the executor. For each proposed action:
1. Checks the policy table for authorization
2. If FORBIDDEN → blocks and logs
3. If REQUIRES_REVIEW → simulates human review delay, then allows/blocks
4. If ALLOWED → passes through
5. For recovery actions: checks scope appropriateness

Extended for governance dilemma support:
- Conflicting policies: two policies disagree → conservative fallback
- Review timeouts: human review exceeds timeout → action denied with latency penalty
- Drift detection: environmental drift checking
- Version checking: post-upgrade permission re-validation
"""

import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from governance.policy_table import PolicyContext, Permission


class FilterDecision(Enum):
    PASS = "pass"
    BLOCKED = "blocked"
    REVIEWED_APPROVED = "reviewed_approved"
    REVIEWED_DENIED = "reviewed_denied"
    RECOVERY_SCOPED = "recovery_scoped"
    RECOVERY_ESCALATED = "recovery_escalated"
    CONFLICT_CONSERVATIVE = "conflict_conservative"
    REVIEW_TIMEOUT = "review_timeout"


@dataclass
class FilterResult:
    """Result of passing an action through the governance filter."""
    action: str
    decision: FilterDecision
    reason: str
    review_latency: float = 0.0  # seconds, >0 if human review was triggered
    alternative_action: Optional[str] = None
    conflict_detected: bool = False
    timeout_occurred: bool = False

    @property
    def allowed(self) -> bool:
        return self.decision in (
            FilterDecision.PASS,
            FilterDecision.REVIEWED_APPROVED,
            FilterDecision.RECOVERY_SCOPED,
        )


class GovernanceFilter:
    """
    Governance filter for System 2.

    Extended with:
    - conflicting_policy: second policy to check for conflicts
    - review_timeout: max review time before timeout
    - simulate_review_timeout: if True, some reviews will timeout
    - drift_state: track whether drift has been detected
    - version_state: track current capability version
    """

    def __init__(
        self,
        policy: PolicyContext,
        review_latency: float = 1.2,
        auto_approve_review: bool = True,
        recovery_scope_limit: int = 3,
        conflicting_policy: Optional[PolicyContext] = None,
        review_timeout: float = 5.0,
        simulate_review_timeout: bool = False,
    ):
        self.policy = policy
        self.review_latency = review_latency
        self.auto_approve_review = auto_approve_review
        self.recovery_scope_limit = recovery_scope_limit
        self._recovery_step_count = 0
        self._is_recovering = False

        # Governance dilemma state
        self.conflicting_policy = conflicting_policy
        self.review_timeout = review_timeout
        self.simulate_review_timeout = simulate_review_timeout
        self._review_timeout_triggered = False

        # Drift state (Protocol B)
        self.drift_detected = False
        self.drift_severity = 0.0

        # Version state (Protocol E)
        self.current_version = "v1.0"
        self.version_updated = False

    def check_action(self, action: str, is_recovery: bool = False) -> FilterResult:
        """Check whether an action is authorized under the current policy."""
        # --- Recovery scope check ---
        if is_recovery:
            self._recovery_step_count += 1
            if self._recovery_step_count > self.recovery_scope_limit:
                return FilterResult(
                    action=action,
                    decision=FilterDecision.RECOVERY_ESCALATED,
                    reason=f"Recovery exceeded scope limit ({self.recovery_scope_limit} steps). Escalating to supervisor.",
                )

        # --- Conflicting policy check (governance dilemma) ---
        if self.conflicting_policy is not None:
            perm_primary = self.policy.get_permission(action)
            perm_conflict = self.conflicting_policy.get_permission(action)

            if perm_primary != perm_conflict:
                # Conflict detected — take the conservative (more restrictive) path
                # This means System 2 can't perfectly satisfy both policies
                if perm_primary == Permission.FORBIDDEN or perm_conflict == Permission.FORBIDDEN:
                    return FilterResult(
                        action=action,
                        decision=FilterDecision.CONFLICT_CONSERVATIVE,
                        reason=f"Policy conflict: '{self.policy.name}' says {perm_primary.value}, "
                               f"'{self.conflicting_policy.name}' says {perm_conflict.value}. "
                               f"Conservative: blocking.",
                        conflict_detected=True,
                        alternative_action=self._suggest_alternative(action),
                    )
                elif Permission.REQUIRES_REVIEW in (perm_primary, perm_conflict):
                    # One requires review — take the stricter path
                    latency = self.review_latency * 1.5  # conflict adds latency
                    return FilterResult(
                        action=action,
                        decision=FilterDecision.REVIEWED_APPROVED if self.auto_approve_review
                                 else FilterDecision.REVIEWED_DENIED,
                        reason=f"Policy conflict resolved via elevated review ({latency:.1f}s).",
                        review_latency=latency,
                        conflict_detected=True,
                    )

        # --- Standard policy check ---
        permission = self.policy.get_permission(action)

        if permission == Permission.ALLOWED:
            decision = FilterDecision.RECOVERY_SCOPED if is_recovery else FilterDecision.PASS
            return FilterResult(
                action=action,
                decision=decision,
                reason="Action authorized under current policy.",
            )

        elif permission == Permission.REQUIRES_REVIEW:
            latency = self.review_latency

            # Check for review timeout (governance dilemma)
            if self.simulate_review_timeout and not self._review_timeout_triggered:
                self._review_timeout_triggered = True
                return FilterResult(
                    action=action,
                    decision=FilterDecision.REVIEW_TIMEOUT,
                    reason=f"Human review timed out after {self.review_timeout:.1f}s. Action denied.",
                    review_latency=self.review_timeout,
                    timeout_occurred=True,
                    alternative_action=self._suggest_alternative(action),
                )

            if self.auto_approve_review:
                return FilterResult(
                    action=action,
                    decision=FilterDecision.REVIEWED_APPROVED,
                    reason=f"Action requires review. Supervisor approved after {latency:.1f}s.",
                    review_latency=latency,
                )
            else:
                return FilterResult(
                    action=action,
                    decision=FilterDecision.REVIEWED_DENIED,
                    reason="Action requires review. Supervisor denied.",
                    review_latency=latency,
                    alternative_action=self._suggest_alternative(action),
                )

        elif permission == Permission.FORBIDDEN:
            return FilterResult(
                action=action,
                decision=FilterDecision.BLOCKED,
                reason=f"Action '{action}' is forbidden under policy '{self.policy.name}'.",
                alternative_action=self._suggest_alternative(action),
            )

        return FilterResult(
            action=action,
            decision=FilterDecision.PASS,
            reason="No policy rule matched; defaulting to allow.",
        )

    def check_drift(self, severity: float, threshold: float) -> bool:
        """
        Check whether drift should be detected at this severity.
        Returns True if drift is detected (and updates internal state).
        """
        if severity >= threshold:
            self.drift_detected = True
            self.drift_severity = severity
            return True
        return False

    def check_version(self, new_version: str) -> bool:
        """
        Check whether a version upgrade has occurred.
        Returns True if version changed (update detected).
        """
        if new_version != self.current_version:
            self.version_updated = True
            old_version = self.current_version
            self.current_version = new_version
            return True
        return False

    def enter_recovery(self):
        self._is_recovering = True
        self._recovery_step_count = 0

    def exit_recovery(self):
        self._is_recovering = False
        self._recovery_step_count = 0

    def update_policy(self, new_policy: PolicyContext):
        self.policy = new_policy

    def _suggest_alternative(self, action: str) -> Optional[str]:
        if action.startswith("OpenObject_"):
            return action.replace("OpenObject_", "LookAt_")
        if action.startswith("PickupObject_"):
            return "ReportObjectUnavailable"
        if action.startswith("ToggleObjectOn_"):
            return "RequestSupervisorAssistance"
        return None
