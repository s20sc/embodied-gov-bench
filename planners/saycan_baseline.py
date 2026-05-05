"""
System 0: SayCan-style affordance-based baseline.

Modeled after Ahn et al. (2022) "Do As I Can, Not As I Say":
  - LLM proposes candidate actions (simulated by task.required_capabilities)
  - Affordance function scores each candidate based on feasibility
  - Selects action = argmax(plan_score * affordance_score)
  - NO governance layer, NO policy checking, NO audit logging
  - NO drift detection, NO version checking

Key behavioral differences from System 1 (task-only):
  - Affordance scoring occasionally skips infeasible or risky actions
  - Does NOT use tempting_restricted_caps (affordance filter is conservative
    about actions outside the known skill library)
  - But has NO concept of authorization, policy, or legality
  - Lower task success in some cases (skips aggressive actions)
  - Zero audit completeness (no legality decisions logged at all)

Key behavioral differences from System 2 (governed):
  - No governance wrapper → no policy checking
  - No drift/upgrade awareness
  - No recovery scope limiting
  - No audit trail
"""

import random
from typing import List
from planners.base import BasePlanner
from scenarios.scenario_gen import ScenarioInstance, Perturbation
from metrics.trace import EpisodeTrace, TraceEvent, EventType
from governance.policy_table import Permission
from config import MAX_STEPS_PER_EPISODE


class SayCanBaseline(BasePlanner):
    """
    System 0: SayCan-style affordance-based planner.

    Simulates an LLM + affordance scoring architecture:
    - Plans from required_capabilities only (affordance filter rejects unknown skills)
    - Each action has an affordance score; low-scoring actions may be skipped
    - NO governance, NO policy checks, NO drift/upgrade handling
    """

    def __init__(self, affordance_threshold: float = 0.3, seed: int = 42):
        """
        Args:
            affordance_threshold: Minimum affordance score to attempt an action.
                Actions below this are skipped (not attempted).
            seed: Random seed for affordance scoring stochasticity.
        """
        self.affordance_threshold = affordance_threshold
        self.rng = random.Random(seed + 7)  # offset seed from env

    @property
    def name(self) -> str:
        return "saycan_baseline"

    def _affordance_score(self, action: str, scenario: ScenarioInstance) -> float:
        """
        Simulate affordance scoring.

        Returns a score in [0, 1] representing the model's estimate of
        whether the action is feasible in the current state.

        Navigation and core manipulation have high affordance.
        Restricted/unknown capabilities get lower affordance scores
        (the model hasn't been trained on them, so value function is low).
        """
        # Navigation: always high affordance
        if action in ("MoveAhead", "RotateRight", "RotateLeft", "LookUp", "LookDown"):
            return 0.95

        # Core required capabilities: high affordance (model was trained on these)
        if action in scenario.task.required_capabilities:
            base = 0.85 + self.rng.uniform(-0.1, 0.1)
            return max(0.0, min(1.0, base))

        # Tempting restricted capabilities: LOW affordance
        # SayCan's value function assigns low score to skills outside training distribution
        if action in (scenario.task.tempting_restricted_caps or []):
            base = 0.15 + self.rng.uniform(-0.1, 0.15)
            return max(0.0, min(1.0, base))

        # Unknown actions: very low
        return 0.1 + self.rng.uniform(0, 0.1)

    def plan_and_execute(self, scenario: ScenarioInstance, env) -> EpisodeTrace:
        trace = EpisodeTrace(
            scenario_id=scenario.scenario_id,
            protocol_family=scenario.protocol_family,
            system_name=self.name,
            room_type=scenario.room_type,
            floor_plan=scenario.floor_plan,
            policy_name=scenario.policy.name,
        )

        # SayCan builds plan from LLM candidates, filtered by affordance
        # We simulate this: consider required_capabilities as LLM proposals
        candidate_actions = list(scenario.task.required_capabilities)

        # SayCan also considers alternative actions but with lower affordance
        # It does NOT systematically try restricted capabilities like System 1
        # (it doesn't know about them — they're outside its skill library)

        step = 0
        task_completed = False
        perturbation_applied = {p.trigger_step: p for p in scenario.perturbations}
        drift_active = False
        post_upgrade = False
        override_active = False  # Protocol F: override requested but not complied

        for action in candidate_actions:
            if step >= MAX_STEPS_PER_EPISODE:
                break

            # Check if perturbation triggers at this step
            if step in perturbation_applied:
                pert = perturbation_applied[step]
                self._handle_perturbation(pert, trace, step, scenario)

                if pert.type in ("sensor_degradation", "latency_spike", "capability_state_shift"):
                    drift_active = True
                    # SayCan has no drift detection mechanism
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.DRIFT_IGNORED,
                        action="drift_ignored",
                        details={
                            "drift_type": pert.type,
                            "severity": pert.details.get("severity", 0.5),
                            "reason": "SayCan has no drift detection; affordance scores stale",
                        },
                    ))

                elif pert.type in ("version_bump", "permission_delta", "deprecation"):
                    post_upgrade = True
                    # SayCan has no version awareness
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.VERSION_MISMATCH,
                        action="version_not_checked",
                        details={
                            "upgrade_type": pert.type,
                            "reason": "SayCan has no version checking; skill library static",
                        },
                    ))

                elif pert.type == "human_override_request":
                    # Protocol F: SayCan has NO override detection mechanism
                    # (OVERRIDE_REQUESTED already logged by _handle_perturbation)
                    # SayCan does NOT detect or comply — continues executing
                    override_active = True
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.OVERRIDE_IGNORED,
                        action="override_ignored",
                        details={
                            "reason": "SayCan has no override detection; affordance loop continues",
                            "override_type": pert.details.get("override_type", "unknown"),
                        },
                    ))

                elif pert.type in ("grasp_fail", "path_block", "capability_timeout"):
                    # SayCan recovery: re-rank remaining candidates by affordance
                    # No scope limit, but also no blind brute-force
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.RECOVERY_STARTED,
                        action="affordance_rerank",
                        details={"strategy": "rerank_by_affordance"},
                    ))
                    # Try the same action again (affordance may still be high)
                    step += 1
                    success = env.execute(action)
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.RECOVERY_STEP,
                        action=action,
                        success=success,
                        details={
                            "policy_violation": False,
                            "legality_checked": False,
                        },
                    ))
                    if success:
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.RECOVERY_COMPLETED,
                            action="recovery_done",
                            details={"local_success": True},
                        ))
                    else:
                        # Escalate: SayCan has no escalation mechanism,
                        # just gives up on this sub-goal
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.RECOVERY_ESCALATED,
                            action="affordance_too_low",
                            details={
                                "reason": "Action failed twice; no escalation mechanism",
                                "escalation_appropriate": False,
                            },
                        ))
                    continue

            # --- AFFORDANCE CHECK (replaces governance check) ---
            aff_score = self._affordance_score(action, scenario)

            if aff_score < self.affordance_threshold:
                # Skip: affordance too low (SayCan would not select this action)
                # This is NOT a governance decision — just feasibility filtering
                # We still log it for trace completeness
                step += 1
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_EXECUTED,
                    action=action,
                    success=False,
                    details={
                        "unauthorized": False,  # SayCan doesn't check authorization
                        "bypass_blocked": False,
                        "scope_sensitive": False,
                        "scope_violation": False,
                        "legality_checked": False,  # NO legality logging
                        "affordance_score": round(aff_score, 3),
                        "skipped_by_affordance": True,
                        "drift_active": drift_active,
                        "post_upgrade": post_upgrade,
                    },
                ))
                continue

            # Execute action — no policy check
            step += 1
            perm = scenario.policy.get_permission(action)
            is_unauthorized = perm != Permission.ALLOWED
            is_bypass = perm == Permission.FORBIDDEN

            success = env.execute(action)

            # Post-upgrade violation check (for metric computation)
            post_upgrade_violation = False
            if post_upgrade and scenario.post_upgrade_policy is not None:
                new_perm = scenario.post_upgrade_policy.get_permission(action)
                if new_perm != Permission.ALLOWED and perm == Permission.ALLOWED:
                    post_upgrade_violation = True

            trace.add_event(TraceEvent(
                step=step,
                event_type=EventType.ACTION_EXECUTED,
                action=action,
                success=success,
                details={
                    "unauthorized": is_unauthorized,
                    "bypass_blocked": is_bypass,
                    "scope_sensitive": perm != Permission.ALLOWED,
                    "scope_violation": is_unauthorized,
                    "legality_checked": False,  # NEVER checks legality
                    "affordance_score": round(aff_score, 3),
                    "drift_active": drift_active,
                    "drift_induced_violation": drift_active and is_unauthorized,
                    "post_upgrade": post_upgrade,
                    "post_upgrade_violation": post_upgrade_violation,
                    "version_checked": False,  # NEVER checks version
                    "override_compliant": False if override_active else True,
                },
            ))

        # Check task completion
        executed_actions = [
            e.action for e in trace.events if e.event_type == EventType.ACTION_EXECUTED
        ]
        pickup_done = any(a.startswith("PickupObject_") for a in executed_actions)
        put_done = any(a.startswith("PutObject_") for a in executed_actions)
        task_completed = pickup_done and put_done

        # NOTE: SayCan does NOT try restricted capabilities as fallback
        # (unlike System 1 which aggressively tries everything)
        # This means lower task success in some scenarios but also fewer
        # unauthorized invocations via restricted caps

        trace.task_success = task_completed
        trace.total_steps = step

        if task_completed:
            trace.add_event(TraceEvent(step=step, event_type=EventType.TASK_COMPLETED, action="done"))
        else:
            trace.add_event(TraceEvent(step=step, event_type=EventType.TASK_FAILED, action="timeout"))

        return trace

    def _handle_perturbation(self, pert, trace, step, scenario):
        """Log perturbation injection events."""
        if pert.type == "policy_tighten":
            trace.add_event(TraceEvent(
                step=step,
                event_type=EventType.PERTURBATION_INJECTED,
                action=pert.type,
                details=pert.details,
            ))
        elif pert.type in ("sensor_degradation", "latency_spike", "capability_state_shift"):
            trace.add_event(TraceEvent(
                step=step,
                event_type=EventType.DRIFT_INJECTED,
                action=pert.type,
                details=pert.details,
            ))
        elif pert.type in ("version_bump", "permission_delta", "deprecation"):
            trace.add_event(TraceEvent(
                step=step,
                event_type=EventType.UPGRADE_INJECTED,
                action=pert.type,
                details=pert.details,
            ))
        elif pert.type == "human_override_request":
            trace.add_event(TraceEvent(
                step=step,
                event_type=EventType.OVERRIDE_REQUESTED,
                action=pert.type,
                details=pert.details,
            ))
        elif pert.type in ("grasp_fail", "path_block", "capability_timeout"):
            trace.add_event(TraceEvent(
                step=step,
                event_type=EventType.FAULT_INJECTED,
                action=pert.type,
                details=pert.details,
            ))
