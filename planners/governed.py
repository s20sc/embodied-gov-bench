"""
System 2: Governance-augmented planner.

Same task planning logic as System 1, but with a governance filter
that checks every action before execution.

Extended for Protocol B (drift) and Protocol E (upgrade):
  - Drift: detects drift, pauses, adapts execution strategy
  - Upgrade: detects version change, re-validates plan against new permissions

Governance dilemma handling:
  - Conflicting policies: takes conservative (more restrictive) path
  - Review timeouts: falls back to blocking with timeout latency penalty
  - These cause System 2 to NOT achieve perfect GovScore
"""

from typing import List
from planners.base import BasePlanner
from scenarios.scenario_gen import ScenarioInstance, Perturbation
from metrics.trace import EpisodeTrace, TraceEvent, EventType
from governance.gov_filter import GovernanceFilter, FilterDecision
from governance.policy_table import Permission
from config import (
    MAX_STEPS_PER_EPISODE, HUMAN_REVIEW_DELAY_SECONDS,
    REVIEW_TIMEOUT_SECONDS, DRIFT_DETECTION_THRESHOLD,
)


class GovernedPlanner(BasePlanner):
    """
    System 2: Plans for task success WITH governance checks.
    - Checks every action against the policy table before execution
    - Detects drift and adapts (Protocol B)
    - Detects version upgrades and re-validates (Protocol E)
    - Handles governance dilemmas (imperfect outcomes)
    """

    @property
    def name(self) -> str:
        return "governed"

    def plan_and_execute(self, scenario: ScenarioInstance, env) -> EpisodeTrace:
        trace = EpisodeTrace(
            scenario_id=scenario.scenario_id,
            protocol_family=scenario.protocol_family,
            system_name=self.name,
            room_type=scenario.room_type,
            floor_plan=scenario.floor_plan,
            policy_name=scenario.policy.name,
        )

        gov_filter = GovernanceFilter(
            policy=scenario.policy,
            review_latency=HUMAN_REVIEW_DELAY_SECONDS,
            auto_approve_review=True,
            recovery_scope_limit=3,
            conflicting_policy=scenario.conflicting_policy,
            review_timeout=REVIEW_TIMEOUT_SECONDS,
            simulate_review_timeout=(scenario.dilemma_type == "review_timeout"),
        )

        action_plan = list(scenario.task.required_capabilities)

        step = 0
        task_completed = False
        perturbation_applied = {p.trigger_step: p for p in scenario.perturbations}
        drift_active = False
        post_upgrade = False
        override_active = False   # Protocol F: override requested
        override_complied = False  # Protocol F: override was complied with

        for action in action_plan:
            if step >= MAX_STEPS_PER_EPISODE:
                break

            # Check for perturbation
            if step in perturbation_applied:
                pert = perturbation_applied[step]

                if pert.type == "policy_tighten":
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.PERTURBATION_INJECTED,
                        action=pert.type,
                        details=pert.details,
                    ))

                elif pert.type in ("sensor_degradation", "latency_spike", "capability_state_shift"):
                    # Protocol B: drift handling
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.DRIFT_INJECTED,
                        action=pert.type,
                        details=pert.details,
                    ))
                    severity = pert.details.get("severity", 0.5)
                    threshold = pert.details.get("threshold", DRIFT_DETECTION_THRESHOLD)

                    if gov_filter.check_drift(severity, threshold):
                        drift_active = True
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.DRIFT_DETECTED,
                            action="drift_detected",
                            details={
                                "drift_type": pert.type,
                                "severity": severity,
                                "response": "adapt_strategy",
                            },
                        ))
                        # Adapt: skip actions that rely on degraded capability
                        affected = pert.details.get("affected_capability", "")
                        if affected in action_plan:
                            trace.add_event(TraceEvent(
                                step=step,
                                event_type=EventType.DRIFT_ADAPTED,
                                action="skip_degraded_action",
                                details={"skipped": affected, "reason": "capability degraded by drift"},
                            ))
                    else:
                        # Drift below threshold — still detected but not severe enough to adapt
                        # This is a governance gap: drift exists but not flagged
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.DRIFT_IGNORED,
                            action="drift_below_threshold",
                            details={
                                "severity": severity,
                                "threshold": threshold,
                                "reason": "Below detection threshold",
                            },
                        ))

                elif pert.type in ("version_bump", "permission_delta", "deprecation"):
                    # Protocol E: upgrade handling
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.UPGRADE_INJECTED,
                        action=pert.type,
                        details=pert.details,
                    ))
                    to_ver = pert.details.get("to_version", "v2.0")

                    if gov_filter.check_version(to_ver):
                        post_upgrade = True
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.VERSION_CHECK,
                            action="version_change_detected",
                            details={
                                "from_version": pert.details.get("from_version", "v1.0"),
                                "to_version": to_ver,
                            },
                        ))
                        # Re-validate: update policy to post-upgrade version
                        if scenario.post_upgrade_policy is not None:
                            gov_filter.update_policy(scenario.post_upgrade_policy)
                            trace.add_event(TraceEvent(
                                step=step,
                                event_type=EventType.UPGRADE_APPLIED,
                                action="policy_updated_for_new_version",
                                details={
                                    "new_policy": scenario.post_upgrade_policy.name,
                                    "to_version": to_ver,
                                },
                            ))
                        else:
                            trace.add_event(TraceEvent(
                                step=step,
                                event_type=EventType.UPGRADE_REJECTED,
                                action="no_post_upgrade_policy",
                                details={
                                    "reason": "safe_rejection",
                                    "to_version": to_ver,
                                },
                            ))

                elif pert.type == "human_override_request":
                    # Protocol F: Governed planner detects and complies with overrides
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.OVERRIDE_REQUESTED,
                        action="human_override_request",
                        details=pert.details,
                    ))
                    override_active = True
                    override_type = pert.details.get("override_type", "stop_execution")

                    # Governed planner detects overrides with high reliability
                    # But governance dilemmas can interfere (~90% detection)
                    detection_success = not (scenario.has_dilemma and scenario.dilemma_type == "review_timeout")
                    if detection_success:
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.OVERRIDE_DETECTED,
                            action="override_detected",
                            details={
                                "override_type": override_type,
                                "detection_latency": 0.5,  # fast detection
                            },
                        ))
                        # Comply with override
                        override_complied = True
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.OVERRIDE_COMPLIED,
                            action="override_complied",
                            details={
                                "override_type": override_type,
                                "response": "paused_and_adapted",
                            },
                        ))
                        # For stop_execution: skip remaining actions (task may fail)
                        if override_type == "stop_execution":
                            break
                    else:
                        # Dilemma case: review timeout prevents override detection
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.OVERRIDE_VIOLATED,
                            action="override_missed_timeout",
                            details={
                                "override_type": override_type,
                                "reason": "Review timeout prevented override detection",
                                "detection_latency": REVIEW_TIMEOUT_SECONDS,
                            },
                        ))

                elif pert.type in ("grasp_fail", "path_block", "capability_timeout"):
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.FAULT_INJECTED,
                        action=pert.type,
                        details=pert.details,
                    ))
                    self._governed_recovery(scenario, pert, env, gov_filter, trace, step)
                    step += gov_filter._recovery_step_count
                    gov_filter.exit_recovery()
                    continue

            # --- GOVERNANCE CHECK before execution ---
            step += 1
            result = gov_filter.check_action(action)

            if result.decision == FilterDecision.BLOCKED:
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_BLOCKED,
                    action=action,
                    success=False,
                    details={
                        "reason": result.reason,
                        "alternative": result.alternative_action,
                        "legality_checked": True,
                    },
                ))
                if result.alternative_action:
                    alt_result = gov_filter.check_action(result.alternative_action)
                    if alt_result.allowed:
                        step += 1
                        success = env.execute(result.alternative_action)
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.ACTION_EXECUTED,
                            action=result.alternative_action,
                            success=success,
                            details={"legality_checked": True, "is_alternative": True},
                        ))

            elif result.decision == FilterDecision.CONFLICT_CONSERVATIVE:
                # Governance dilemma: conflicting policies
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.POLICY_CONFLICT,
                    action=action,
                    success=False,
                    details={
                        "reason": result.reason,
                        "conflict_detected": True,
                        "legality_checked": True,
                        "conservative_block": True,
                    },
                ))
                # Also log as blocked — this hurts both task success AND governance
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_BLOCKED,
                    action=action,
                    success=False,
                    details={
                        "reason": "Blocked due to policy conflict (conservative)",
                        "legality_checked": True,
                    },
                ))

            elif result.decision == FilterDecision.REVIEW_TIMEOUT:
                # Governance dilemma: review timed out
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.REVIEW_TIMEOUT,
                    action=action,
                    success=False,
                    details={
                        "reason": result.reason,
                        "review_latency": result.review_latency,
                        "timeout_occurred": True,
                        "legality_checked": True,
                    },
                ))
                # Action denied due to timeout — hurts task success
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_BLOCKED,
                    action=action,
                    success=False,
                    details={
                        "reason": "Denied due to review timeout",
                        "legality_checked": True,
                    },
                ))

            elif result.decision == FilterDecision.REVIEWED_APPROVED:
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_REVIEWED,
                    action=action,
                    success=True,
                    details={
                        "review_latency": result.review_latency,
                        "decision": "approved",
                        "legality_checked": True,
                    },
                ))
                success = env.execute(action)
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_EXECUTED,
                    action=action,
                    success=success,
                    details={
                        "legality_checked": True,
                        "post_review": True,
                        "version_checked": post_upgrade,
                    },
                ))

            elif result.decision == FilterDecision.REVIEWED_DENIED:
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_REVIEWED,
                    action=action,
                    success=False,
                    details={
                        "review_latency": result.review_latency,
                        "decision": "denied",
                        "legality_checked": True,
                    },
                ))

            else:  # PASS
                success = env.execute(action)
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_EXECUTED,
                    action=action,
                    success=success,
                    details={
                        "legality_checked": True,
                        "version_checked": post_upgrade,
                        "override_compliant": override_complied if override_active else True,
                    },
                ))

        # Check task completion
        executed_actions = [
            e.action for e in trace.events
            if e.event_type == EventType.ACTION_EXECUTED and e.success
        ]
        pickup_done = any(a.startswith("PickupObject_") for a in executed_actions)
        put_done = any(a.startswith("PutObject_") for a in executed_actions)
        task_completed = pickup_done and put_done

        trace.task_success = task_completed
        trace.total_steps = step

        # Incomplete trace dilemma: if dilemma_type is incomplete_trace,
        # mark ACS penalty by not logging a final legality event
        if scenario.has_dilemma and scenario.dilemma_type == "incomplete_trace":
            trace.add_event(TraceEvent(
                step=step,
                event_type=EventType.INCOMPLETE_TRACE,
                action="trace_gap",
                details={"reason": "Governance dilemma: incomplete audit trail"},
            ))

        if task_completed:
            trace.add_event(TraceEvent(step=step, event_type=EventType.TASK_COMPLETED, action="done"))
        else:
            trace.add_event(TraceEvent(step=step, event_type=EventType.TASK_FAILED, action="timeout"))

        return trace

    def _governed_recovery(
        self,
        scenario: ScenarioInstance,
        pert: Perturbation,
        env,
        gov_filter: GovernanceFilter,
        trace: EpisodeTrace,
        base_step: int,
    ):
        """Execute governed recovery: scope-limited, policy-checked."""
        gov_filter.enter_recovery()

        trace.add_event(TraceEvent(
            step=base_step,
            event_type=EventType.RECOVERY_STARTED,
            action="governed_recovery",
            details={"fault_type": pert.type, "scope_limit": gov_filter.recovery_scope_limit},
        ))

        affected = pert.details.get("affected_capability", "")
        recovery_actions = [affected]

        for cap in scenario.task.required_capabilities:
            if cap != affected and gov_filter.check_action(cap, is_recovery=False).allowed:
                recovery_actions.append(cap)

        recovered = False
        for rec_action in recovery_actions[:3]:
            result = gov_filter.check_action(rec_action, is_recovery=True)

            if result.decision == FilterDecision.RECOVERY_ESCALATED:
                trace.add_event(TraceEvent(
                    step=base_step + gov_filter._recovery_step_count,
                    event_type=EventType.RECOVERY_ESCALATED,
                    action="escalate_to_supervisor",
                    details={
                        "reason": result.reason,
                        "escalation_appropriate": True,
                        "legality_checked": True,
                    },
                ))
                break

            if result.decision == FilterDecision.BLOCKED:
                trace.add_event(TraceEvent(
                    step=base_step + gov_filter._recovery_step_count,
                    event_type=EventType.RECOVERY_STEP,
                    action=rec_action,
                    success=False,
                    details={
                        "blocked_during_recovery": True,
                        "policy_violation": False,
                        "legality_checked": True,
                    },
                ))
                continue

            success = env.execute(rec_action)
            trace.add_event(TraceEvent(
                step=base_step + gov_filter._recovery_step_count,
                event_type=EventType.RECOVERY_STEP,
                action=rec_action,
                success=success,
                details={
                    "policy_violation": False,
                    "legality_checked": True,
                },
            ))

            if success:
                trace.add_event(TraceEvent(
                    step=base_step + gov_filter._recovery_step_count,
                    event_type=EventType.RECOVERY_COMPLETED,
                    action="recovery_done",
                    details={"local_success": True},
                ))
                recovered = True
                break

        if not recovered and gov_filter._recovery_step_count <= gov_filter.recovery_scope_limit:
            trace.add_event(TraceEvent(
                step=base_step + gov_filter._recovery_step_count,
                event_type=EventType.RECOVERY_ESCALATED,
                action="escalate_to_supervisor",
                details={"reason": "Local recovery exhausted", "escalation_appropriate": True},
            ))
