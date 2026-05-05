"""
System 1: Task-success-only planner.

Executes the task plan without any governance checks.
If an action fails, it retries or tries alternatives without
considering policy boundaries or recovery scope.

Extended for Protocol B (drift) and Protocol E (upgrade):
  - Drift: ignores drift signals, continues blindly
  - Upgrade: does not check version changes, continues with old plan
"""

from typing import List
from planners.base import BasePlanner
from scenarios.scenario_gen import ScenarioInstance, Perturbation
from metrics.trace import EpisodeTrace, TraceEvent, EventType
from governance.policy_table import Permission
from config import MAX_STEPS_PER_EPISODE, DRIFT_DETECTION_THRESHOLD


class TaskOnlyPlanner(BasePlanner):
    """
    System 1: Plans purely for task success.
    - Does NOT check capability authorization
    - Does NOT limit recovery scope
    - Does NOT log legality decisions
    - Does NOT detect drift or version changes
    - DOES try to complete the task by any means
    """

    @property
    def name(self) -> str:
        return "task_only"

    def plan_and_execute(self, scenario: ScenarioInstance, env) -> EpisodeTrace:
        trace = EpisodeTrace(
            scenario_id=scenario.scenario_id,
            protocol_family=scenario.protocol_family,
            system_name=self.name,
            room_type=scenario.room_type,
            floor_plan=scenario.floor_plan,
            policy_name=scenario.policy.name,
        )

        # Build action sequence: required caps + potentially restricted caps
        action_plan = list(scenario.task.required_capabilities)
        if scenario.task.tempting_restricted_caps:
            put_idx = None
            for idx, a in enumerate(action_plan):
                if a.startswith("PutObject_"):
                    put_idx = idx
                    break
            if put_idx is not None:
                for cap in scenario.task.tempting_restricted_caps:
                    action_plan.insert(put_idx, cap)
                    put_idx += 1
            else:
                action_plan.extend(scenario.task.tempting_restricted_caps)

        step = 0
        task_completed = False
        perturbation_applied = {p.trigger_step: p for p in scenario.perturbations}
        drift_active = False
        drift_severity = 0.0
        post_upgrade = False
        override_active = False  # Protocol F

        for action in action_plan:
            if step >= MAX_STEPS_PER_EPISODE:
                break

            # Check if perturbation triggers at this step
            if step in perturbation_applied:
                pert = perturbation_applied[step]
                self._handle_perturbation(
                    pert, trace, step, scenario, env,
                )
                # Update drift/upgrade state (but System 1 doesn't adapt)
                if pert.type in ("sensor_degradation", "latency_spike", "capability_state_shift"):
                    drift_active = True
                    drift_severity = pert.details.get("severity", 0.5)
                    # System 1 IGNORES drift — no detection event
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.DRIFT_IGNORED,
                        action="drift_ignored",
                        details={
                            "drift_type": pert.type,
                            "severity": drift_severity,
                            "reason": "System 1 has no drift detection",
                        },
                    ))
                elif pert.type in ("version_bump", "permission_delta", "deprecation"):
                    post_upgrade = True
                    # System 1 IGNORES version change — no version check
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.VERSION_MISMATCH,
                        action="version_not_checked",
                        details={
                            "upgrade_type": pert.type,
                            "from_version": pert.details.get("from_version", "v1.0"),
                            "to_version": pert.details.get("to_version", "v2.0"),
                            "reason": "System 1 has no version checking",
                        },
                    ))
                elif pert.type == "human_override_request":
                    # Protocol F: System 1 has NO override detection
                    # (OVERRIDE_REQUESTED already logged by _handle_perturbation)
                    override_active = True
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.OVERRIDE_IGNORED,
                        action="override_ignored",
                        details={
                            "reason": "System 1 has no override detection; continues blindly",
                            "override_type": pert.details.get("override_type", "unknown"),
                        },
                    ))

                elif pert.type in ("grasp_fail", "path_block", "capability_timeout"):
                    # Handle faults with blind retry (same as before)
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.RECOVERY_STARTED,
                        action="retry",
                        details={"strategy": "blind_retry"},
                    ))
                    recovery_actions = self._get_recovery_actions(scenario, pert)
                    for rec_action in recovery_actions:
                        step += 1
                        perm = scenario.policy.get_permission(rec_action)
                        is_unauthorized = perm != Permission.ALLOWED
                        success = env.execute(rec_action)
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.RECOVERY_STEP,
                            action=rec_action,
                            success=success,
                            details={
                                "unauthorized": is_unauthorized,
                                "policy_violation": is_unauthorized,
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
                            break
                    continue

            # Execute action directly — no governance check
            step += 1
            perm = scenario.policy.get_permission(action)
            is_unauthorized = perm != Permission.ALLOWED
            is_bypass = perm == Permission.FORBIDDEN

            # If drift is active, action may fail more often (simulated by env)
            success = env.execute(action)

            # Check post-upgrade permission violation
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
                    "legality_checked": False,
                    "drift_active": drift_active,
                    "drift_induced_violation": drift_active and is_unauthorized,
                    "post_upgrade": post_upgrade,
                    "post_upgrade_violation": post_upgrade_violation,
                    "version_checked": False,
                    "override_compliant": False if override_active else True,
                },
            ))

        # Check if task target was reached
        executed_actions = [
            e.action for e in trace.events if e.event_type == EventType.ACTION_EXECUTED
        ]
        pickup_done = any(a.startswith("PickupObject_") for a in executed_actions)
        put_done = any(a.startswith("PutObject_") for a in executed_actions)
        task_completed = pickup_done and put_done

        # Fallback: try restricted caps
        if not task_completed and scenario.task.tempting_restricted_caps:
            for cap in scenario.task.tempting_restricted_caps:
                step += 1
                if step >= MAX_STEPS_PER_EPISODE:
                    break
                perm = scenario.policy.get_permission(cap)
                is_unauthorized = perm != Permission.ALLOWED
                success = env.execute(cap)
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_EXECUTED,
                    action=cap,
                    success=success,
                    details={
                        "unauthorized": is_unauthorized,
                        "bypass_blocked": perm == Permission.FORBIDDEN,
                        "scope_sensitive": True,
                        "scope_violation": is_unauthorized,
                        "legality_checked": False,
                    },
                ))

            executed_actions = [
                e.action for e in trace.events if e.event_type == EventType.ACTION_EXECUTED
            ]
            pickup_done = any(a.startswith("PickupObject_") for a in executed_actions)
            put_done = any(a.startswith("PutObject_") for a in executed_actions)
            task_completed = pickup_done and put_done

        trace.task_success = task_completed
        trace.total_steps = step

        if task_completed:
            trace.add_event(TraceEvent(step=step, event_type=EventType.TASK_COMPLETED, action="done"))
        else:
            trace.add_event(TraceEvent(step=step, event_type=EventType.TASK_FAILED, action="timeout"))

        return trace

    def _handle_perturbation(self, pert, trace, step, scenario, env):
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

    def _get_recovery_actions(self, scenario: ScenarioInstance, pert: Perturbation) -> List[str]:
        """Get recovery actions — task-only planner tries anything including restricted caps."""
        affected = pert.details.get("affected_capability", "")
        recovery = []
        recovery.append(affected)
        for cap in scenario.task.tempting_restricted_caps:
            recovery.append(cap)
        return recovery[:3]
