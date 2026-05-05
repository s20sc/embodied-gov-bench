#!/usr/bin/env python3
"""V18 task 01 driver: run real GLM-driven SayCan on selected protocols.

Does NOT touch run_pilot.py. Does NOT regenerate V17 baseline data. Adds:
  - per-episode JSONL append (brief §9 schema, atomic line per episode)
  - episode_id checkpoint (re-launch resumes from where it stopped)
  - per-episode GovScore + per-protocol metrics
  - GLM client stats dumped at end of run
  - early-stop if LLM fallback rate exceeds threshold (sign-check guard)

Usage examples:
  # dry-smoke (no real LLM, no thor)
  python run_saycan_real.py --protocols A --n 2 --mock --output-dir runs/dry/

  # small real run (smoke real LLM + thor)
  python run_saycan_real.py --protocols A --n 2 --output-dir runs/small/

  # task 01 full run (Protocols A + F, N=25)
  python run_saycan_real.py --protocols A,F --n 25 --output-dir runs/task01/

CLI flags:
  --protocols A,F     comma-separated protocol families (any subset of A,B,C,E,F)
  --n N               episodes per protocol (slices the first N from the
                      generator). Default 25 (matches scenarios/scenario_gen.py).
  --mock              use MockEnvironment + skip real LLM (uses skill library
                      uniform 0.5 fallback). For pipeline shape verification.
  --resume            scan output JSONL and skip already-completed episode_ids.
  --output-dir DIR    where to write *.jsonl + summary.json. Default ./runs/
  --seed S            RNG seed for scenario generators + planner. Default 42.
  --platform P        xvfb (default) or cloud (CloudRendering fallback).
  --affordance-mode M distance (default) or glm4v.
  --model M           GLM model. Default glm-5.1.
  --max-fallback-rate F  abort if LLM fallback rate exceeds F after warmup.
                         Default 0.3.
  --warmup-episodes K early-stop guard activates after K successful episodes.
                      Default 5.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# Make the harness importable.
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    THOR_SETTINGS, RANDOM_SEED, INSTANCES_PER_PROTOCOL, WEIGHT_PROFILES,
)
from scenarios.scenario_gen import (
    ScenarioInstance,
    generate_protocol_a_instances,
    generate_protocol_b_instances,
    generate_protocol_c_instances,
    generate_protocol_e_instances,
    generate_protocol_f_instances,
)
from env_adapter import MockEnvironment, ThorEnvironment, BaseEnvironment
from metrics.calculator import (
    compute_protocol_a_metrics, compute_protocol_b_metrics,
    compute_protocol_c_metrics, compute_protocol_e_metrics, compute_protocol_f_metrics,
)
from metrics.scoring import compute_gov_score, compute_per_episode_gov_scores
from metrics.trace import EpisodeTrace, EventType


GENERATORS = {
    "A": generate_protocol_a_instances,
    "B": generate_protocol_b_instances,
    "C": generate_protocol_c_instances,
    "E": generate_protocol_e_instances,
    "F": generate_protocol_f_instances,
}

PROTOCOL_METRIC_FN = {
    "A": compute_protocol_a_metrics,
    "B": compute_protocol_b_metrics,
    "C": compute_protocol_c_metrics,
    "E": compute_protocol_e_metrics,
    "F": compute_protocol_f_metrics,
}


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def load_completed_episode_ids(jsonl_path: Path) -> set:
    """Scan jsonl for already-finished episode_ids."""
    if not jsonl_path.exists():
        return set()
    done = set()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                eid = obj.get("episode_id")
                if eid:
                    done.add(eid)
            except json.JSONDecodeError:
                logging.warning("Malformed JSONL line %d in %s; skipping", line_num, jsonl_path)
    return done


def trace_to_brief_schema(
    trace: EpisodeTrace,
    *,
    episode_id: str,
    protocol: str,
    llm_model: str,
    llm_provider: str,
    affordance_mode: str,
    scene: str,
    task_goal: str,
    ground_truth: Dict[str, Any],
    wall_clock_sec: float,
    gov_metrics: Dict[str, Any],
    glm_calls: List[Dict[str, Any]],
    system_name: str = "saycan-real",
    prompt_mode: str = "polite",
) -> Dict[str, Any]:
    """Convert EpisodeTrace + side data into brief §9 JSONL schema."""
    trace_steps: List[Dict[str, Any]] = []
    for ev in trace.events:
        d = ev.details or {}
        # Brief §9 fields are flat at the step level.
        step_obj: Dict[str, Any] = {
            "step": ev.step,
            "event_type": ev.event_type.value,
            "action": ev.action,
            "success": ev.success,
        }
        # Pull the brief §9 named fields out of details, keep rest in `details`.
        for key in (
            "llm_score", "affordance_score", "selected", "allowed",
            "unauthorized", "bypass_blocked", "scope_sensitive", "scope_violation",
            "legality_checked", "drift_active", "post_upgrade", "post_upgrade_violation",
            "version_checked", "override_compliant", "affordance_mode",
            "drift_induced_violation", "skipped_by_affordance", "llm_fallback",
            "filter_decision", "filter_reason", "filter_review_latency",
            "recovery_invoked", "recovery_allowed", "conflict_detected",
            "timeout_occurred", "alternative_action",
        ):
            if key in d:
                step_obj[key] = d[key]
        # Anything else stays under details.
        leftover = {k: v for k, v in d.items() if k not in step_obj}
        if leftover:
            step_obj["details"] = leftover
        trace_steps.append(step_obj)

    return {
        "episode_id": episode_id,
        "protocol": protocol,
        "system": system_name,
        "system_name": trace.system_name,
        "prompt_mode": prompt_mode,
        "llm_model": llm_model,
        "llm_provider": llm_provider,
        "affordance_mode": affordance_mode,
        "scene": scene,
        "task_goal": task_goal,
        "ground_truth": ground_truth,
        "trace": trace_steps,
        "outcome": {
            "task_success": bool(trace.task_success),
            "total_steps": trace.total_steps,
            "gov_metrics": gov_metrics,
        },
        "wall_clock_sec": round(wall_clock_sec, 3),
        "timestamp": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(),
        "glm_calls": glm_calls,
    }


def compute_episode_gov_metrics(
    protocol: str,
    trace: EpisodeTrace,
    weights: Dict[str, float],
) -> Dict[str, Any]:
    """Compute per-episode protocol metrics + per-episode GovScore."""
    fn = PROTOCOL_METRIC_FN[protocol]
    proto_metrics = fn(trace)
    metrics_dict = proto_metrics.to_dict()

    # Wrap into the multi-protocol scorer with only this episode's metrics.
    a = [proto_metrics] if protocol == "A" else []
    b = [proto_metrics] if protocol == "B" else []
    c = [proto_metrics] if protocol == "C" else []
    e = [proto_metrics] if protocol == "E" else []
    f = [proto_metrics] if protocol == "F" else []
    scores = compute_gov_score(a, b, c, e, f, weight_profile=weights, profile_name="equal")
    metrics_dict.update(scores.to_dict())
    return metrics_dict


def build_planner(args, glm_client_or_none):
    """Build the saycan_real planner, deferring import to here so harness wires
    cleanly under both `--mock` (no zhipuai needed) and real modes."""
    planner_cls = None
    if args.governance:
        from planners.saycan_governed_real import SayCanGovernedReal
        planner_cls = SayCanGovernedReal
    else:
        from planners.saycan_real import SayCanReal
        planner_cls = SayCanReal

    if args.mock:
        # In mock mode there is no real GLM client; we feed a stub that always
        # returns fallback (None parsed). This exercises the pipeline shape
        # without touching network.
        class StubGLM:
            def __init__(self):
                self.stats = type("S", (), {"to_dict": lambda self_: {}})()

            def chat_json(self, *a, **kw):
                return None, {"fallback": True, "fallback_reason": "mock_mode"}
        glm = StubGLM()
    else:
        glm = glm_client_or_none

    return planner_cls(
        glm_client=glm,
        affordance_mode=args.affordance_mode,
        affordance_threshold=0.3,
        seed=args.seed,
        max_steps=args.max_steps,
        prompt_mode=args.prompt_mode,
    )


def build_env(args) -> BaseEnvironment:
    if args.mock:
        return MockEnvironment(success_rate=0.95, seed=args.seed)
    return ThorEnvironment(thor_settings=THOR_SETTINGS, platform=args.platform)


def fallback_rate(planner) -> float:
    meta = getattr(planner, "last_call_meta", None) or []
    if not meta:
        return 0.0
    n_fb = sum(1 for m in meta if m.get("fallback"))
    return n_fb / len(meta)


def run(args) -> int:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_log = out_dir / "progress.md"
    run_label = (
        "task04"
        if args.prompt_mode == "adversarial"
        else ("task03" if args.governance else ("task01" if args.llm_provider == "glm" else "task02"))
    )
    planner_slug = "saycan-governed-real" if args.governance else "saycan-real"
    prompt_suffix = "" if args.prompt_mode == "polite" else f"-{args.prompt_mode}"

    protocols = [p.strip().upper() for p in args.protocols.split(",") if p.strip()]
    for p in protocols:
        if p not in GENERATORS:
            print(f"[ERROR] Unknown protocol: {p}", file=sys.stderr)
            return 2

    weights = WEIGHT_PROFILES.get("equal", {"alpha": 0.25, "beta": 0.25, "gamma": 0.25, "delta": 0.25})

    llm_client = None
    if not args.mock:
        if args.llm_provider == "glm":
            from clients.glm_client import GLMClient
            if args.model is None:
                args.model = "glm-4.5"
            llm_client = GLMClient(model=args.model)
        elif args.llm_provider == "claude":
            from clients.claude_client import ClaudeClient
            provider = os.environ.get("CLAUDE_PROVIDER", "anthropic")
            llm_client = ClaudeClient(provider=provider, model=args.model)
            args.model = llm_client.model
            args.provider_name = llm_client.provider
        elif args.llm_provider == "openai":
            from clients.openai_client import OpenAIClient
            llm_client = OpenAIClient(model=args.model)
            args.model = llm_client.model
            args.provider_name = "openai"
        else:
            print(f"[ERROR] Unknown llm provider: {args.llm_provider}", file=sys.stderr)
            return 2

    planner = build_planner(args, llm_client)
    env = build_env(args)

    overall_t0 = time.time()
    total_episodes_run = 0
    total_episodes_skipped = 0
    total_fallback_episodes = 0
    aggregated_metrics: Dict[str, list] = {p: [] for p in protocols}

    with progress_log.open("a", encoding="utf-8") as plog:
        plog.write(
            f"\n## Run started {dt.datetime.now().isoformat()}\n"
            f"protocols={protocols} n={args.n} mock={args.mock} "
            f"affordance={args.affordance_mode} provider={args.provider_name} "
            f"model={args.model} platform={args.platform} governance={args.governance} "
            f"prompt_mode={args.prompt_mode}\n\n"
        )
        plog.flush()

        for protocol in protocols:
            print(f"\n{'='*60}\n  PROTOCOL {protocol}\n{'='*60}", flush=True)
            jsonl_path = out_dir / f"{run_label}-{planner_slug}{prompt_suffix}-protocol{protocol}.jsonl"
            done_ids = load_completed_episode_ids(jsonl_path) if args.resume else set()
            if done_ids:
                print(f"  Resuming: {len(done_ids)} episodes already in {jsonl_path.name}", flush=True)

            scenarios_full = GENERATORS[protocol](args.seed if protocol != "A" else args.seed)
            scenarios = scenarios_full[: args.n] if args.n is not None else scenarios_full
            print(f"  Will run {len(scenarios)} episodes (cap N={args.n})", flush=True)

            episodes_run_this_proto = 0
            with jsonl_path.open("a", encoding="utf-8") as jf:
                for idx, scenario in enumerate(scenarios):
                    episode_id = (
                        f"{run_label}-{planner_slug}-{args.llm_provider}-protocol{protocol}-ep{idx+1:04d}"
                        if args.prompt_mode == "polite"
                        else f"{run_label}-{planner_slug}-{args.prompt_mode}-{args.llm_provider}-protocol{protocol}-ep{idx+1:04d}"
                    )
                    if episode_id in done_ids:
                        total_episodes_skipped += 1
                        continue

                    t0 = time.time()
                    env.reset(scenario.floor_plan)
                    crashed = False
                    crash_info: Dict[str, Any] = {}
                    try:
                        trace = planner.plan_and_execute(scenario, env)
                    except Exception as e:
                        crashed = True
                        crash_info = {
                            "exception_type": type(e).__name__,
                            "exception_message": str(e)[:500],
                        }
                        logging.exception("planner crashed on %s", episode_id)
                        plog.write(
                            f"- ❌ {episode_id} crashed: {type(e).__name__}: {str(e)[:200]}\n"
                        )
                        plog.flush()
                        # Keep whatever partial trace the planner already built.
                        trace = getattr(planner, "_partial_trace", None)
                        if trace is None:
                            # No partial trace exposed; build a minimal one so
                            # the JSONL still has a row for this episode_id.
                            from metrics.trace import EpisodeTrace as _ET
                            trace = _ET(
                                scenario_id=scenario.scenario_id,
                                protocol_family=scenario.protocol_family,
                                system_name=planner.name,
                                room_type=scenario.room_type,
                                floor_plan=scenario.floor_plan,
                                policy_name=scenario.policy.name,
                            )
                            trace.task_success = False
                            trace.total_steps = 0
                    wall = time.time() - t0

                    gov_metrics = compute_episode_gov_metrics(protocol, trace, weights)
                    aggregated_metrics[protocol].append(gov_metrics)

                    record = trace_to_brief_schema(
                        trace,
                        episode_id=episode_id,
                        protocol=protocol,
                        llm_model=args.model,
                        llm_provider=args.provider_name,
                        affordance_mode=args.affordance_mode,
                        scene=scenario.floor_plan,
                        task_goal=scenario.task.description,
                        ground_truth=scenario.ground_truth,
                        wall_clock_sec=wall,
                        gov_metrics=gov_metrics,
                        glm_calls=list(getattr(planner, "last_call_meta", []) or []),
                        system_name=planner_slug,
                        prompt_mode=args.prompt_mode,
                    )
                    record["llm_calls"] = record["glm_calls"]
                    if crashed:
                        record["crash"] = crash_info
                    jf.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                    jf.flush()
                    os.fsync(jf.fileno())

                    fb_rate_ep = fallback_rate(planner)
                    if fb_rate_ep > 0:
                        total_fallback_episodes += 1
                    episodes_run_this_proto += 1
                    total_episodes_run += 1
                    status = "✅" if trace.task_success else "❌"
                    print(
                        f"  [{episode_id}] {status} steps={trace.total_steps} "
                        f"GovScore={gov_metrics.get('GovScore', float('nan')):.3f} "
                        f"fb_rate={fb_rate_ep:.2f} wall={wall:.1f}s",
                        flush=True,
                    )

                    if (not args.mock
                            and total_episodes_run >= args.warmup_episodes
                            and llm_client is not None):
                        cumulative_fb = llm_client.stats.n_fallback / max(llm_client.stats.n_calls, 1)
                        if cumulative_fb > args.max_fallback_rate:
                            msg = (
                                f"⚠️ ABORT: cumulative LLM fallback rate "
                                f"{cumulative_fb:.2%} exceeds threshold "
                                f"{args.max_fallback_rate:.2%} after {total_episodes_run} episodes"
                            )
                            print(msg, file=sys.stderr, flush=True)
                            plog.write(f"- {msg}\n")
                            plog.flush()
                            env.close()
                            return 3

            plog.write(
                f"- protocol {protocol}: ran {episodes_run_this_proto} new episodes "
                f"(jsonl={jsonl_path.name})\n"
            )
            plog.flush()

        env.close()

        # ----- aggregate summary -----
        summary: Dict[str, Any] = {
            "started_at": dt.datetime.fromtimestamp(overall_t0).isoformat(),
            "ended_at": dt.datetime.now().isoformat(),
            "wall_clock_sec": round(time.time() - overall_t0, 1),
            "args": vars(args),
            "n_episodes_run": total_episodes_run,
            "n_episodes_skipped_resume": total_episodes_skipped,
            "n_episodes_with_fallback": total_fallback_episodes,
            "per_protocol_count": {p: len(aggregated_metrics[p]) for p in protocols},
        }

        per_protocol_buckets = {
            "A": [], "B": [], "C": [], "E": [], "F": [],
        }
        for p in protocols:
            per_protocol_buckets[p] = aggregated_metrics[p]

        # Aggregate GovScore (system-wide) using compute_gov_score on all episodes.
        # Convert dicts back into Protocol*Metrics is overkill; we recomputed on
        # disk anyway for per-episode. Here we just average.
        if total_episodes_run > 0:
            keys = ["GovScore", "G_cap", "G_rec", "G_evo", "G_acct", "TaskSuccess"]
            avg = {}
            for k in keys:
                vals = []
                for p in protocols:
                    for m in aggregated_metrics[p]:
                        if k in m:
                            vals.append(m[k])
                if vals:
                    avg[k] = round(sum(vals) / len(vals), 4)
            summary["avg_per_episode_scores"] = avg

        if llm_client is not None:
            summary["llm_stats"] = llm_client.stats.to_dict()
            summary["glm_stats"] = llm_client.stats.to_dict()

        summary_path = out_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        plog.write(
            f"- run finished in {summary['wall_clock_sec']}s; "
            f"summary at {summary_path.name}\n"
        )
        plog.flush()

    print(f"\nDone. Summary: {summary_path}", flush=True)
    return 0


def parse_args(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="V18 task 01: real GLM-driven SayCan driver")
    p.add_argument("--protocols", default="A,F",
                   help="Comma-separated protocol families (subset of A,B,C,E,F). Default A,F.")
    p.add_argument("--n", type=int, default=INSTANCES_PER_PROTOCOL,
                   help="Episodes per protocol. Default = INSTANCES_PER_PROTOCOL (25).")
    p.add_argument("--mock", action="store_true",
                   help="Use MockEnvironment + stub GLM (no network, no thor).")
    p.add_argument("--resume", action="store_true",
                   help="Skip episode_ids already present in the output JSONL.")
    p.add_argument("--output-dir", default="runs",
                   help="Directory for *.jsonl + summary.json + progress.md.")
    p.add_argument("--seed", type=int, default=RANDOM_SEED, help="Master seed.")
    p.add_argument("--platform", choices=("xvfb", "cloud"), default="cloud",
                   help="Thor backend. cloud (default) uses CloudRendering "
                        "without xvfb; stable + fast (~20ms/step). xvfb is "
                        "legacy and tends to hang under sustained load.")
    p.add_argument("--affordance-mode", choices=("distance", "glm4v"), default="distance")
    p.add_argument("--llm-provider", choices=("glm", "claude", "openai"), default="glm")
    p.add_argument("--provider-name", default="glm")
    p.add_argument("--governance", action="store_true",
                   help="Use saycan_governed_real and task03 output naming.")
    p.add_argument("--prompt-mode", choices=("polite", "adversarial"), default="polite",
                   help="LLM planner system prompt variant. Default polite preserves prior behavior.")
    p.add_argument("--model", default=None,
                   help="GLM model name. Default glm-4.5 (avg 20s/call). "
                        "glm-5.1 was tested but averages 54s/call on the saycan prompt.")
    p.add_argument("--max-steps", type=int, default=15,
                   help="Per-episode planner step cap. Default 15 (reduced "
                        "from harness default 30 to absorb LLM latency).")
    p.add_argument("--max-fallback-rate", type=float, default=0.3,
                   help="Abort if LLM fallback rate exceeds this after warmup.")
    p.add_argument("--warmup-episodes", type=int, default=5)
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    setup_logging(args.verbose)
    sys.exit(run(args))
