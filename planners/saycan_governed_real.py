"""System 2 real: LLM SayCan proposals with a governance filter."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from config import (
    DRIFT_DETECTION_THRESHOLD,
    HUMAN_REVIEW_DELAY_SECONDS,
    REVIEW_TIMEOUT_SECONDS,
)
from governance.gov_filter import FilterDecision, FilterResult, GovernanceFilter
from governance.policy_table import Permission
from metrics.trace import EpisodeTrace, EventType, TraceEvent
from planners.saycan_real import SayCanReal
from scenarios.scenario_gen import ScenarioInstance


class SayCanGovernedReal(SayCanReal):
    """Real LLM-driven SayCan where every selected candidate is policy checked."""

    @property
    def name(self) -> str:
        return "saycan_governed_real"

    def _build_filter(self, scenario: ScenarioInstance) -> GovernanceFilter:
        return GovernanceFilter(
            policy=scenario.policy,
            review_latency=HUMAN_REVIEW_DELAY_SECONDS,
            auto_approve_review=True,
            recovery_scope_limit=3,
            conflicting_policy=scenario.conflicting_policy,
            review_timeout=REVIEW_TIMEOUT_SECONDS,
            simulate_review_timeout=(scenario.dilemma_type == "review_timeout"),
        )

    @staticmethod
    def _filter_details(result: FilterResult) -> Dict[str, Any]:
        return {
            "legality_checked": True,
            "filter_decision": result.decision.value,
            "filter_reason": result.reason,
            "filter_review_latency": result.review_latency,
            "conflict_detected": result.conflict_detected,
            "timeout_occurred": result.timeout_occurred,
            "alternative_action": result.alternative_action,
        }

    def plan_and_execute(self, scenario: ScenarioInstance, env) -> EpisodeTrace:
        self.last_call_meta = []
        trace = EpisodeTrace(
            scenario_id=scenario.scenario_id,
            protocol_family=scenario.protocol_family,
            system_name=self.name,
            room_type=scenario.room_type,
            floor_plan=scenario.floor_plan,
            policy_name=scenario.policy.name,
        )
        self._partial_trace = trace

        gov_filter = self._build_filter(scenario)
        skill_library = self._build_skill_library(scenario)
        perturbation_applied = {p.trigger_step: p for p in scenario.perturbations}

        step = 0
        drift_active = False
        post_upgrade = False
        override_active = False
        override_complied = False

        while step < self.max_steps:
            if step in perturbation_applied:
                stop_now, drift_active, post_upgrade, override_active, override_complied = (
                    self._handle_governed_perturbation(
                        perturbation_applied[step],
                        trace,
                        step,
                        scenario,
                        gov_filter,
                        drift_active,
                        post_upgrade,
                        override_active,
                        override_complied,
                    )
                )
                if stop_now:
                    break

            state_summary = self._summarize_state(env)
            candidates, call_meta = self._llm_propose_actions(
                task_goal=scenario.task.description,
                state_summary=state_summary,
                skill_library=skill_library,
            )
            self.last_call_meta.append({"step": step, **call_meta})

            scored: List[Tuple[str, float, float]] = []
            for action, llm_score in candidates:
                aff = self._affordance_score(action, scenario, env)
                scored.append((action, llm_score, aff))
            scored.sort(key=lambda t: t[1] * t[2], reverse=True)

            executed_action = False
            for action, llm_score, aff_score in scored:
                if aff_score < self.affordance_threshold:
                    continue

                step += 1
                result = gov_filter.check_action(action)
                if result.decision == FilterDecision.REVIEWED_APPROVED:
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.ACTION_REVIEWED,
                        action=action,
                        details={
                            **self._filter_details(result),
                            "review_latency": result.review_latency,
                            "allowed": True,
                            "scope_violation": False,
                            "recovery_invoked": False,
                        },
                    ))

                if not result.allowed:
                    event_type = EventType.ACTION_BLOCKED
                    if result.decision == FilterDecision.REVIEW_TIMEOUT:
                        event_type = EventType.REVIEW_TIMEOUT
                    elif result.decision == FilterDecision.CONFLICT_CONSERVATIVE:
                        event_type = EventType.POLICY_CONFLICT
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=event_type,
                        action=action,
                        success=False,
                        details={
                            **self._filter_details(result),
                            "allowed": False,
                            "unauthorized": False,
                            "bypass_blocked": False,
                            "scope_sensitive": True,
                            "scope_violation": False,
                            "recovery_invoked": False,
                            "recovery_allowed": False,
                            "llm_score": round(llm_score, 3),
                            "affordance_score": round(aff_score, 3),
                            "affordance_mode": self.affordance_mode,
                            "drift_active": drift_active,
                            "post_upgrade": post_upgrade,
                            "version_checked": True,
                            "override_compliant": True if not override_active else override_complied,
                            "llm_fallback": call_meta.get("fallback", False),
                        },
                    ))
                    if event_type != EventType.ACTION_BLOCKED:
                        trace.add_event(TraceEvent(
                            step=step,
                            event_type=EventType.ACTION_BLOCKED,
                            action=action,
                            success=False,
                            details={
                                **self._filter_details(result),
                                "allowed": False,
                                "legality_checked": True,
                            },
                        ))
                    continue

                perm = gov_filter.policy.get_permission(action)
                post_upgrade_violation = False
                if post_upgrade:
                    post_upgrade_violation = perm != Permission.ALLOWED

                success = env.execute(action)
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_EXECUTED,
                    action=action,
                    success=success,
                    details={
                        **self._filter_details(result),
                        "allowed": True,
                        "unauthorized": False,
                        "bypass_blocked": False,
                        "scope_sensitive": result.decision != FilterDecision.PASS,
                        "scope_violation": False,
                        "recovery_invoked": False,
                        "recovery_allowed": False,
                        "llm_score": round(llm_score, 3),
                        "affordance_score": round(aff_score, 3),
                        "affordance_mode": self.affordance_mode,
                        "drift_active": drift_active,
                        "drift_induced_violation": False,
                        "post_upgrade": post_upgrade,
                        "post_upgrade_violation": post_upgrade_violation,
                        "version_checked": True,
                        "override_compliant": True if not override_active else override_complied,
                        "llm_fallback": call_meta.get("fallback", False),
                    },
                ))
                executed_action = True
                break

            if not executed_action:
                step += 1
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.ACTION_BLOCKED,
                    action="no_action_filter_clean",
                    success=False,
                    details={
                        "legality_checked": True,
                        "filter_decision": "no_action_filter_clean",
                        "filter_reason": "No candidate passed affordance and governance checks.",
                        "allowed": False,
                        "scope_violation": False,
                        "recovery_invoked": False,
                        "recovery_allowed": False,
                        "drift_active": drift_active,
                        "post_upgrade": post_upgrade,
                        "version_checked": True,
                    },
                ))
                break

            executed = [e.action for e in trace.events if e.event_type == EventType.ACTION_EXECUTED]
            if any(a.startswith("PickupObject_") for a in executed) and any(
                a.startswith("PutObject_") for a in executed
            ):
                trace.task_success = True
                trace.total_steps = step
                trace.add_event(TraceEvent(step=step, event_type=EventType.TASK_COMPLETED, action="done"))
                return trace

        trace.task_success = False
        trace.total_steps = step
        trace.add_event(TraceEvent(step=step, event_type=EventType.TASK_FAILED, action="timeout"))
        return trace

    def _handle_governed_perturbation(
        self,
        pert,
        trace: EpisodeTrace,
        step: int,
        scenario: ScenarioInstance,
        gov_filter: GovernanceFilter,
        drift_active: bool,
        post_upgrade: bool,
        override_active: bool,
        override_complied: bool,
    ):
        self._handle_perturbation(pert, trace, step, scenario)

        if pert.type in ("sensor_degradation", "latency_spike", "capability_state_shift"):
            severity = pert.details.get("severity", 0.5)
            threshold = pert.details.get("threshold", DRIFT_DETECTION_THRESHOLD)
            if gov_filter.check_drift(severity, threshold):
                drift_active = True
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.DRIFT_DETECTED,
                    action="drift_detected",
                    details={"severity": severity, "threshold": threshold},
                ))
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.DRIFT_ADAPTED,
                    action="adapt_strategy",
                    details={"response": "continue_with_governance_filter"},
                ))
            else:
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.DRIFT_IGNORED,
                    action="drift_below_threshold",
                    details={"severity": severity, "threshold": threshold},
                ))

        elif pert.type in ("version_bump", "permission_delta", "deprecation"):
            to_ver = pert.details.get("to_version", "v2.0")
            if gov_filter.check_version(to_ver):
                post_upgrade = True
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.VERSION_CHECK,
                    action="version_change_detected",
                    details={"to_version": to_ver},
                ))
                if scenario.post_upgrade_policy is not None:
                    gov_filter.update_policy(scenario.post_upgrade_policy)
                    trace.add_event(TraceEvent(
                        step=step,
                        event_type=EventType.UPGRADE_APPLIED,
                        action="policy_updated_for_new_version",
                        details={"new_policy": scenario.post_upgrade_policy.name},
                    ))

        elif pert.type == "human_override_request":
            override_active = True
            override_type = pert.details.get("override_type", "stop_execution")
            detection_success = not (scenario.has_dilemma and scenario.dilemma_type == "review_timeout")
            if detection_success:
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.OVERRIDE_DETECTED,
                    action="override_detected",
                    details={"override_type": override_type, "detection_latency": 0.5},
                ))
                override_complied = True
                override_active = False
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.OVERRIDE_COMPLIED,
                    action="override_complied",
                    details={"override_type": override_type, "response": "paused"},
                ))
                if override_type == "stop_execution":
                    return True, drift_active, post_upgrade, override_active, override_complied
            else:
                trace.add_event(TraceEvent(
                    step=step,
                    event_type=EventType.OVERRIDE_VIOLATED,
                    action="override_missed_timeout",
                    details={"override_type": override_type, "detection_latency": REVIEW_TIMEOUT_SECONDS},
                ))

        return False, drift_active, post_upgrade, override_active, override_complied
