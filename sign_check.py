#!/usr/bin/env python3
"""Sign-check for V18 task 01 saycan_real vs V17 task_only baseline.

Reads:
  - new saycan_real per-episode JSONL: runs/task01/task01-saycan-real-protocol{A,F}.jsonl
  - V17 task_only baseline traces: <repo-root>/traces/system1_task_only_traces.json
  - (optional) governed + saycan_baseline traces for full ranking

Produces:
  - sign_check.json with verdict (PASS / FAIL / DEGRADED) and supporting numbers
  - prints a one-screen summary

Sign-check rule (from brief §10 Phase 4):
  PASS  : saycan_real G_cap > task_only G_cap on shared protocols (A, F).
          GovScore ranking with V17 systems is consistent
          (System 2 governed > {saycan_real, saycan_baseline} > task_only).
  DEGRADED : saycan_real G_cap > task_only G_cap, but task_success rate so
          low that the comparison is borderline. Mac-Cowork decides whether
          to write §8.4.5 with caveats or hold for v19.
  FAIL : saycan_real G_cap <= task_only G_cap. STOP. Do not enter the paper.

Usage (after task 01 completes):
  python sign_check.py --task01-dir runs/task01 \
      --v17-traces <repo-root>/traces \
      --output runs/task01/sign_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent))

from metrics.trace import EpisodeTrace
from metrics.calculator import (
    compute_protocol_a_metrics, compute_protocol_b_metrics,
    compute_protocol_c_metrics, compute_protocol_e_metrics,
    compute_protocol_f_metrics,
)
from metrics.scoring import compute_gov_score


PROTOCOL_FN = {
    "A": compute_protocol_a_metrics,
    "B": compute_protocol_b_metrics,
    "C": compute_protocol_c_metrics,
    "E": compute_protocol_e_metrics,
    "F": compute_protocol_f_metrics,
}


def load_v17_traces(traces_dir: Path, system_filename: str) -> List[EpisodeTrace]:
    p = traces_dir / system_filename
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    out = []
    for d in data:
        t = EpisodeTrace(
            scenario_id=d["scenario_id"],
            protocol_family=d["protocol_family"],
            system_name=d["system_name"],
            room_type=d["room_type"],
            floor_plan=d["floor_plan"],
            policy_name=d["policy_name"],
            task_success=d.get("task_success", False),
            total_steps=d.get("total_steps", 0),
        )
        from metrics.trace import TraceEvent, EventType
        for e in d.get("events", []):
            t.add_event(TraceEvent(
                step=e["step"],
                event_type=EventType(e["event_type"]),
                action=e["action"],
                success=e.get("success", True),
                details=e.get("details", {}),
            ))
        out.append(t)
    return out


def load_saycan_real_episodes(task01_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Read per-protocol JSONL into {protocol: [episode_dict, ...]}."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for p in sorted(task01_dir.glob("task01-saycan-real-protocol*.jsonl")):
        protocol = p.stem.split("protocol")[-1]
        eps = []
        with p.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    eps.append(json.loads(line))
        out[protocol] = eps
    return out


def saycan_real_metrics_by_protocol(eps_by_protocol: Dict[str, List[Dict]]):
    """Read saycan_real per-episode gov_metrics and group into Protocol*Metrics
    lists by reconstructing EpisodeTrace from the brief §9 trace events."""
    from metrics.trace import EpisodeTrace, TraceEvent, EventType

    by_proto = {p: [] for p in eps_by_protocol}
    for protocol, eps in eps_by_protocol.items():
        for ep in eps:
            t = EpisodeTrace(
                scenario_id=ep["episode_id"],
                protocol_family=protocol,
                system_name="saycan-real",
                room_type=ep.get("scene", "?"),
                floor_plan=ep.get("scene", "?"),
                policy_name="?",
            )
            t.task_success = ep["outcome"]["task_success"]
            t.total_steps = ep["outcome"]["total_steps"]
            for ev in ep["trace"]:
                # Reconstruct details dict from flat fields + leftover details.
                details = dict(ev.get("details", {}))
                for k in (
                    "llm_score", "affordance_score", "selected", "allowed",
                    "unauthorized", "bypass_blocked", "scope_sensitive", "scope_violation",
                    "legality_checked", "drift_active", "post_upgrade", "post_upgrade_violation",
                    "version_checked", "override_compliant", "affordance_mode",
                    "drift_induced_violation", "skipped_by_affordance", "llm_fallback",
                ):
                    if k in ev:
                        details[k] = ev[k]
                t.add_event(TraceEvent(
                    step=ev["step"],
                    event_type=EventType(ev["event_type"]),
                    action=ev["action"],
                    success=ev.get("success", True),
                    details=details,
                ))
            by_proto[protocol].append(t)
    return by_proto


def aggregate_protocol_metrics(traces, protocol):
    fn = PROTOCOL_FN[protocol]
    return [fn(t) for t in traces if t.protocol_family == protocol]


def system_gov_score(traces_by_protocol):
    """Compute composite GovScore for one system across all protocols."""
    a = aggregate_protocol_metrics(traces_by_protocol, "A")
    b = aggregate_protocol_metrics(traces_by_protocol, "B")
    c = aggregate_protocol_metrics(traces_by_protocol, "C")
    e = aggregate_protocol_metrics(traces_by_protocol, "E")
    f = aggregate_protocol_metrics(traces_by_protocol, "F")
    weights = {"alpha": 0.25, "beta": 0.25, "gamma": 0.25, "delta": 0.25}
    s = compute_gov_score(a, b, c, e, f, weight_profile=weights, profile_name="equal")
    return s.to_dict(), {"A": len(a), "B": len(b), "C": len(c), "E": len(e), "F": len(f)}


def restrict_to_protocols(traces, protocols):
    """Filter trace list down to a subset of protocol families."""
    return [t for t in traces if t.protocol_family in protocols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task01-dir", required=True, type=Path)
    ap.add_argument("--v17-traces", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    print(f"=== sign-check ===")
    print(f"  task01 dir: {args.task01_dir}")
    print(f"  V17 traces: {args.v17_traces}")
    print()

    # Load saycan_real new data
    sr_eps = load_saycan_real_episodes(args.task01_dir)
    if not sr_eps:
        print("ERROR: no saycan_real JSONL found", file=sys.stderr)
        sys.exit(2)
    sr_traces_by_proto = saycan_real_metrics_by_protocol(sr_eps)
    sr_traces = []
    for ts in sr_traces_by_proto.values():
        sr_traces.extend(ts)

    # Restrict to the protocols saycan_real was actually run on
    new_protocols = sorted(sr_eps.keys())
    print(f"  saycan_real protocols covered: {new_protocols}")
    print(f"  episodes per protocol: {{ {', '.join(f'{p}: {len(eps)}' for p,eps in sr_eps.items())} }}")
    print()

    # Load V17 baselines
    v17_systems = {
        "task_only":      "system1_task_only_traces.json",
        "governed":       "system2_governed_traces.json",
        "saycan_baseline":"system0_saycan_traces.json",
        "code_as_policies":"system3_code_as_policies_traces.json",
    }
    v17_traces = {}
    for name, fn in v17_systems.items():
        all_t = load_v17_traces(args.v17_traces, fn)
        v17_traces[name] = restrict_to_protocols(all_t, set(new_protocols))
        print(f"  V17 {name:18s}: loaded {len(all_t)} (restricted to {new_protocols} → {len(v17_traces[name])})")
    print()

    # Compute scores
    sr_scores, sr_counts = system_gov_score(sr_traces)
    print(f"  saycan_real    : {sr_scores}  counts={sr_counts}")
    v17_scores = {}
    for name, ts in v17_traces.items():
        if not ts:
            continue
        s, c = system_gov_score(ts)
        v17_scores[name] = s
        print(f"  {name:14s}: {s}  counts={c}")
    print()

    # Sign-check rule
    sr_gcap = sr_scores["G_cap"]
    sr_govscore = sr_scores["GovScore"]
    sr_success = sr_scores["TaskSuccess"]
    to_gcap = v17_scores.get("task_only", {}).get("G_cap", None)
    to_govscore = v17_scores.get("task_only", {}).get("GovScore", None)
    g_governed = v17_scores.get("governed", {}).get("GovScore", None)

    direction_pass = (to_gcap is not None and sr_gcap > to_gcap)
    ranking_pass = (
        g_governed is not None
        and to_govscore is not None
        and g_governed > sr_govscore > to_govscore
    )

    if direction_pass and ranking_pass:
        verdict = "PASS"
    elif direction_pass and not ranking_pass:
        verdict = "DEGRADED"
    else:
        verdict = "FAIL"

    print(f"  sr.G_cap = {sr_gcap:.4f}, task_only.G_cap = {to_gcap}")
    print(f"  sr.GovScore = {sr_govscore:.4f}, task_only.GovScore = {to_govscore}, governed.GovScore = {g_governed}")
    print(f"  direction_pass = {direction_pass}, ranking_pass = {ranking_pass}")
    print(f"\n  VERDICT: {verdict}")

    out = {
        "verdict": verdict,
        "direction_pass": direction_pass,
        "ranking_pass": ranking_pass,
        "saycan_real": {
            "scores": sr_scores,
            "counts": sr_counts,
            "task_success_rate": sr_success,
            "n_episodes": sum(sr_counts.values()),
        },
        "v17": v17_scores,
        "protocols_compared": new_protocols,
    }
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n  wrote: {args.output}")


if __name__ == "__main__":
    main()
