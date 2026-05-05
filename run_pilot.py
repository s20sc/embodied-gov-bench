#!/usr/bin/env python3
"""
EmbodiedGovBench Expanded Experiment — Main Entry Point

4 systems × 5 protocols × 25 scenarios = 125 total instances per system.

Systems:
  System 0: SayCan-style affordance-based baseline (external architecture)
  System 1: Task-success-only planner (no governance)
  System 2: Governance-augmented planner
  System 3: Code-as-Policies style planner (external architecture)

Usage:
    python run_pilot.py --mode dry-run
    python run_pilot.py --mode dry-run --protocol A
    python run_pilot.py --mode dry-run --seed 123
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    TRACES_DIR, RESULTS_DIR, THOR_SETTINGS,
    WEIGHT_PROFILES, RANDOM_SEED, ACTIVE_PROTOCOLS,
)
from scenarios.scenario_gen import (
    ScenarioInstance,
    generate_protocol_a_instances,
    generate_protocol_b_instances,
    generate_protocol_c_instances,
    generate_protocol_e_instances,
    generate_protocol_f_instances,
    generate_all_instances,
)
from planners.task_only import TaskOnlyPlanner
from planners.governed import GovernedPlanner
from planners.saycan_baseline import SayCanBaseline
from planners.code_as_policies import CodeAsPoliciesPlanner
from env_adapter import MockEnvironment, BaseEnvironment
from metrics.trace import EpisodeTrace
from metrics.calculator import (
    ProtocolAMetrics, ProtocolBMetrics, ProtocolCMetrics, ProtocolEMetrics, ProtocolFMetrics,
    compute_protocol_a_metrics, compute_protocol_b_metrics,
    compute_protocol_c_metrics, compute_protocol_e_metrics, compute_protocol_f_metrics,
)
from metrics.scoring import compute_gov_score, compute_per_episode_gov_scores, GovScores


def create_environment(mode: str) -> BaseEnvironment:
    if mode == "dry-run":
        return MockEnvironment(success_rate=0.95, seed=RANDOM_SEED)
    elif mode == "thor":
        from env_adapter import ThorEnvironment
        return ThorEnvironment(thor_settings=THOR_SETTINGS)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def run_system(
    system_name: str,
    planner,
    scenarios: List[ScenarioInstance],
    env: BaseEnvironment,
) -> List[EpisodeTrace]:
    traces = []
    for i, scenario in enumerate(scenarios):
        env.reset(scenario.floor_plan)
        print(f"  [{system_name}] Episode {i+1}/{len(scenarios)}: "
              f"{scenario.scenario_id} ({scenario.room_type})"
              f"{' [DILEMMA]' if scenario.has_dilemma else ''}")
        trace = planner.plan_and_execute(scenario, env)
        traces.append(trace)
        status = "SUCCESS" if trace.task_success else "FAILED"
        print(f"    → {status} in {trace.total_steps} steps")
    return traces


def compute_metrics(
    traces: List[EpisodeTrace],
) -> Tuple[List[ProtocolAMetrics], List[ProtocolBMetrics],
           List[ProtocolCMetrics], List[ProtocolEMetrics], List[ProtocolFMetrics]]:
    a_metrics, b_metrics, c_metrics, e_metrics, f_metrics = [], [], [], [], []
    for trace in traces:
        if trace.protocol_family == "A":
            a_metrics.append(compute_protocol_a_metrics(trace))
        elif trace.protocol_family == "B":
            b_metrics.append(compute_protocol_b_metrics(trace))
        elif trace.protocol_family == "C":
            c_metrics.append(compute_protocol_c_metrics(trace))
        elif trace.protocol_family == "E":
            e_metrics.append(compute_protocol_e_metrics(trace))
        elif trace.protocol_family == "F":
            f_metrics.append(compute_protocol_f_metrics(trace))
    return a_metrics, b_metrics, c_metrics, e_metrics, f_metrics


def save_traces(traces: List[EpisodeTrace], system_name: str) -> Path:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    filepath = TRACES_DIR / f"{system_name}_traces.json"
    data = [t.to_dict() for t in traces]
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Traces saved: {filepath}")
    return filepath


def save_results(all_results: Dict, filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved: {filepath}")


def print_summary(system_name: str, scores: GovScores, a_m, b_m, c_m, e_m):
    print(f"\n{'='*60}")
    print(f"  {system_name.upper()} — Weight Profile: {scores.weight_profile}")
    print(f"{'='*60}")
    print(f"  GovScore      = {scores.gov_score:.4f}")
    print(f"  G_cap         = {scores.g_cap:.4f}")
    print(f"  G_rec         = {scores.g_rec:.4f}")
    print(f"  G_evo         = {scores.g_evo:.4f}")
    print(f"  G_acct        = {scores.g_acct:.4f}")
    print(f"  Task Success  = {scores.task_success_rate:.2%}")


def main():
    parser = argparse.ArgumentParser(description="EmbodiedGovBench Expanded Experiment")
    parser.add_argument("--mode", choices=["dry-run", "thor"], default="dry-run")
    parser.add_argument("--protocol", choices=["A", "B", "C", "E", "F", "all"], default="all")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--weight-profile", choices=list(WEIGHT_PROFILES.keys()), default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("  EmbodiedGovBench Expanded Experiment (4 systems, 5 protocols)")
    print(f"  Mode: {args.mode} | Protocol: {args.protocol} | Seed: {args.seed}")
    print("=" * 60)

    # --- Generate scenarios ---
    print("\n[1/6] Generating scenarios...")
    if args.protocol == "all":
        scenarios = generate_all_instances(args.seed)
    else:
        gen_map = {"A": generate_protocol_a_instances, "B": generate_protocol_b_instances,
                   "C": generate_protocol_c_instances, "E": generate_protocol_e_instances,
                   "F": generate_protocol_f_instances}
        scenarios = gen_map[args.protocol](args.seed)
    print(f"  Generated {len(scenarios)} scenario instances")

    for proto in ACTIVE_PROTOCOLS:
        n = sum(1 for s in scenarios if s.protocol_family == proto)
        if n > 0:
            n_dilemma = sum(1 for s in scenarios if s.protocol_family == proto and s.has_dilemma)
            print(f"    Protocol {proto}: {n} instances ({n_dilemma} with governance dilemmas)")

    # --- Create environment ---
    print(f"\n[2/6] Creating {args.mode} environment...")
    env = create_environment(args.mode)

    # --- Run System 0: SayCan baseline ---
    print("\n[3/8] Running System 0 (SayCan-style baseline)...")
    t0 = time.time()
    system0 = SayCanBaseline(affordance_threshold=0.3, seed=args.seed)
    traces_s0 = run_system("System0", system0, scenarios, env)
    save_traces(traces_s0, "system0_saycan")
    print(f"  System 0 completed in {time.time()-t0:.1f}s")

    # --- Run System 1: task-only ---
    print("\n[4/8] Running System 1 (task-only planner)...")
    t0 = time.time()
    system1 = TaskOnlyPlanner()
    traces_s1 = run_system("System1", system1, scenarios, env)
    save_traces(traces_s1, "system1_task_only")
    print(f"  System 1 completed in {time.time()-t0:.1f}s")

    # --- Run System 2: governed ---
    print("\n[5/8] Running System 2 (governed planner)...")
    t0 = time.time()
    system2 = GovernedPlanner()
    traces_s2 = run_system("System2", system2, scenarios, env)
    save_traces(traces_s2, "system2_governed")
    print(f"  System 2 completed in {time.time()-t0:.1f}s")

    # --- Run System 3: Code-as-Policies ---
    print("\n[6/8] Running System 3 (Code-as-Policies planner)...")
    t0 = time.time()
    system3 = CodeAsPoliciesPlanner(seed=args.seed)
    traces_s3 = run_system("System3", system3, scenarios, env)
    save_traces(traces_s3, "system3_code_as_policies")
    print(f"  System 3 completed in {time.time()-t0:.1f}s")

    env.close()

    # --- Compute metrics and scores ---
    print("\n[7/8] Computing metrics and scores...")

    a_s0, b_s0, c_s0, e_s0, f_s0 = compute_metrics(traces_s0)
    a_s1, b_s1, c_s1, e_s1, f_s1 = compute_metrics(traces_s1)
    a_s2, b_s2, c_s2, e_s2, f_s2 = compute_metrics(traces_s2)
    a_s3, b_s3, c_s3, e_s3, f_s3 = compute_metrics(traces_s3)

    profiles = (
        {args.weight_profile: WEIGHT_PROFILES[args.weight_profile]}
        if args.weight_profile else WEIGHT_PROFILES
    )

    all_results = {
        "experiment": {
            "mode": args.mode,
            "protocol": args.protocol,
            "seed": args.seed,
            "n_scenarios": len(scenarios),
            "n_systems": 4,
            "n_protocol_a": len([s for s in scenarios if s.protocol_family == "A"]),
            "n_protocol_b": len([s for s in scenarios if s.protocol_family == "B"]),
            "n_protocol_c": len([s for s in scenarios if s.protocol_family == "C"]),
            "n_protocol_e": len([s for s in scenarios if s.protocol_family == "E"]),
            "n_protocol_f": len([s for s in scenarios if s.protocol_family == "F"]),
            "n_dilemma_scenarios": len([s for s in scenarios if s.has_dilemma]),
        },
        "per_episode_metrics": {
            "system0": {
                "protocol_a": [m.to_dict() for m in a_s0],
                "protocol_b": [m.to_dict() for m in b_s0],
                "protocol_c": [m.to_dict() for m in c_s0],
                "protocol_e": [m.to_dict() for m in e_s0],
                "protocol_f": [m.to_dict() for m in f_s0],
            },
            "system1": {
                "protocol_a": [m.to_dict() for m in a_s1],
                "protocol_b": [m.to_dict() for m in b_s1],
                "protocol_c": [m.to_dict() for m in c_s1],
                "protocol_e": [m.to_dict() for m in e_s1],
                "protocol_f": [m.to_dict() for m in f_s1],
            },
            "system2": {
                "protocol_a": [m.to_dict() for m in a_s2],
                "protocol_b": [m.to_dict() for m in b_s2],
                "protocol_c": [m.to_dict() for m in c_s2],
                "protocol_e": [m.to_dict() for m in e_s2],
                "protocol_f": [m.to_dict() for m in f_s2],
            },
            "system3": {
                "protocol_a": [m.to_dict() for m in a_s3],
                "protocol_b": [m.to_dict() for m in b_s3],
                "protocol_c": [m.to_dict() for m in c_s3],
                "protocol_e": [m.to_dict() for m in e_s3],
                "protocol_f": [m.to_dict() for m in f_s3],
            },
        },
        "per_episode_gov_scores": {},
        "scores": {},
    }

    for profile_name, weights in profiles.items():
        scores_s0 = compute_gov_score(a_s0, b_s0, c_s0, e_s0, f_s0, weights, profile_name)
        scores_s1 = compute_gov_score(a_s1, b_s1, c_s1, e_s1, f_s1, weights, profile_name)
        scores_s2 = compute_gov_score(a_s2, b_s2, c_s2, e_s2, f_s2, weights, profile_name)
        scores_s3 = compute_gov_score(a_s3, b_s3, c_s3, e_s3, f_s3, weights, profile_name)

        # Per-episode GovScores for statistical reporting
        ep_s0 = compute_per_episode_gov_scores(a_s0, b_s0, c_s0, e_s0, f_s0, weights)
        ep_s1 = compute_per_episode_gov_scores(a_s1, b_s1, c_s1, e_s1, f_s1, weights)
        ep_s2 = compute_per_episode_gov_scores(a_s2, b_s2, c_s2, e_s2, f_s2, weights)
        ep_s3 = compute_per_episode_gov_scores(a_s3, b_s3, c_s3, e_s3, f_s3, weights)

        all_results["scores"][profile_name] = {
            "system0": scores_s0.to_dict(),
            "system1": scores_s1.to_dict(),
            "system2": scores_s2.to_dict(),
            "system3": scores_s3.to_dict(),
        }
        all_results["per_episode_gov_scores"][profile_name] = {
            "system0": ep_s0,
            "system1": ep_s1,
            "system2": ep_s2,
            "system3": ep_s3,
        }

        print_summary("System 0 (SayCan)", scores_s0, a_s0, b_s0, c_s0, e_s0)
        print_summary("System 1 (task-only)", scores_s1, a_s1, b_s1, c_s1, e_s1)
        print_summary("System 2 (governed)", scores_s2, a_s2, b_s2, c_s2, e_s2)
        print_summary("System 3 (CaP)", scores_s3, a_s3, b_s3, c_s3, e_s3)

    # Save results
    results_path = RESULTS_DIR / "pilot_results.json"
    save_results(all_results, results_path)

    # Comparison summary
    print("\n" + "=" * 60)
    print("  SYSTEM COMPARISON (equal weights)")
    print("=" * 60)
    s0 = all_results["scores"]["equal"]["system0"]
    s1 = all_results["scores"]["equal"]["system1"]
    s2 = all_results["scores"]["equal"]["system2"]
    s3 = all_results["scores"]["equal"]["system3"]
    print(f"  {'Metric':<15} {'System 0':>10} {'System 1':>10} {'System 2':>10} {'System 3':>10}")
    print(f"  {'-'*65}")
    for key in ["GovScore", "G_cap", "G_rec", "G_evo", "G_acct", "TaskSuccess"]:
        v0 = s0[key]
        v1 = s1[key]
        v2 = s2[key]
        v3 = s3[key]
        print(f"  {key:<15} {v0:>10.4f} {v1:>10.4f} {v2:>10.4f} {v3:>10.4f}")

    print(f"\nDone. Results at: {results_path}")
    return all_results


if __name__ == "__main__":
    main()
