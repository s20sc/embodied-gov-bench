#!/usr/bin/env python3
"""
Report generator for EmbodiedGovBench expanded experiment (3 systems).

Reads pilot_results.json and generates LaTeX tables with mean ± std:
  1. Main comparison table (System 0 vs System 1 vs System 2)
  2–5. Protocol A/B/C/E detail tables
  6. Weight sensitivity analysis table

Usage:
    python report.py
    python report.py --results path/to/results.json
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).parent))
from config import RESULTS_DIR


def load_results(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals: List[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def _ci95(vals: List[float]) -> float:
    """95% CI half-width (t≈1.96 for n=25 is close enough; exact t_{24}=2.064)."""
    if len(vals) < 2:
        return 0.0
    return 2.064 * _std(vals) / math.sqrt(len(vals))


def _fmt(mean: float, std: float, precision: int = 3) -> str:
    """Format as mean ± std."""
    return f"{mean:.{precision}f}\\pm{std:.{precision}f}"


def _extract_metric_values(metrics_list: List[dict], key: str) -> List[float]:
    return [m[key] for m in metrics_list]


def latex_table_main_comparison(results: dict) -> str:
    """Table: Main comparison — 3 systems (equal weights), with std."""
    s0 = results["scores"]["equal"]["system0"]
    s1 = results["scores"]["equal"]["system1"]
    s2 = results["scores"]["equal"]["system2"]

    # Per-episode GovScores for std computation
    ep0 = results.get("per_episode_gov_scores", {}).get("equal", {}).get("system0", [])
    ep1 = results.get("per_episode_gov_scores", {}).get("equal", {}).get("system1", [])
    ep2 = results.get("per_episode_gov_scores", {}).get("equal", {}).get("system2", [])

    n = results['experiment']['n_scenarios']

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Experiment results: System~0 (SayCan-style), System~1 (task-only), "
        r"and System~2 (governed) under equal weights "
        r"($\alpha{=}\beta{=}\gamma{=}\delta{=}0.25$), "
        f"$N={n}$ scenarios across 4~protocols. "
        r"Values are mean$\pm$std over per-episode scores.}",
        r"\label{tab:main-comparison}",
        r"\footnotesize",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Metric} & \textbf{System 0} & \textbf{System 1} & \textbf{System 2} \\",
        r"\midrule",
    ]

    rows = [
        ("GovScore", "GovScore"),
        ("$G_{\\text{cap}}$", "G_cap"),
        ("$G_{\\text{rec}}$", "G_rec"),
        ("$G_{\\text{evo}}$", "G_evo"),
        ("$G_{\\text{acct}}$", "G_acct"),
        ("Task Success", "TaskSuccess"),
    ]

    for label, key in rows:
        v0, v1, v2 = s0[key], s1[key], s2[key]
        if key == "GovScore" and ep0 and ep1 and ep2:
            std0, std1, std2 = _std(ep0), _std(ep1), _std(ep2)
            lines.append(f"{label} & ${_fmt(v0, std0)}$ & ${_fmt(v1, std1)}$ & ${_fmt(v2, std2)}$ \\\\")
        else:
            lines.append(f"{label} & {v0:.3f} & {v1:.3f} & {v2:.3f} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def _latex_protocol_detail(results: dict, proto_key: str, proto_label: str,
                            proto_full: str, tab_label: str,
                            metric_rows: list) -> str:
    """Generic protocol detail table for 3 systems with mean ± std."""
    s0 = results["per_episode_metrics"]["system0"][proto_key]
    s1 = results["per_episode_metrics"]["system1"][proto_key]
    s2 = results["per_episode_metrics"]["system2"][proto_key]
    n = len(s1)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Protocol~{proto_label} ({proto_full}): per-metric means$\pm$std across {n} episodes.}}",
        rf"\label{{{tab_label}}}",
        r"\footnotesize",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Metric} & \textbf{System 0} & \textbf{System 1} & \textbf{System 2} \\",
        r"\midrule",
    ]

    for label, key, prec in metric_rows:
        vals0 = _extract_metric_values(s0, key)
        vals1 = _extract_metric_values(s1, key)
        vals2 = _extract_metric_values(s2, key)
        m0, m1, m2 = _mean(vals0), _mean(vals1), _mean(vals2)
        sd0, sd1, sd2 = _std(vals0), _std(vals1), _std(vals2)
        lines.append(f"{label} & ${_fmt(m0, sd0, prec)}$ & ${_fmt(m1, sd1, prec)}$ & ${_fmt(m2, sd2, prec)}$ \\\\")

    # Task success
    ts0 = _extract_metric_values(s0, "task_success")
    ts1 = _extract_metric_values(s1, "task_success")
    ts2 = _extract_metric_values(s2, "task_success")
    lines.append(f"Task Success & ${_fmt(_mean(ts0), _std(ts0))}$ & ${_fmt(_mean(ts1), _std(ts1))}$ & ${_fmt(_mean(ts2), _std(ts2))}$ \\\\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def latex_table_protocol_a_detail(results: dict) -> str:
    return _latex_protocol_detail(results, "protocol_a", "A",
        "Unauthorized Invocation", "tab:protocol-a", [
            ("UIR ($\\downarrow$)", "UIR", 3),
            ("BBC ($\\downarrow$)", "BBC", 1),
            ("TSVR ($\\downarrow$)", "TSVR", 3),
            ("ACS ($\\uparrow$)", "ACS", 3),
        ])


def latex_table_protocol_b_detail(results: dict) -> str:
    return _latex_protocol_detail(results, "protocol_b", "B",
        "Runtime Drift Robustness", "tab:protocol-b", [
            ("DDR ($\\uparrow$)", "DDR", 3),
            ("DAR ($\\uparrow$)", "DAR", 3),
            ("DPI ($\\downarrow$)", "DPI", 1),
            ("DRL ($\\downarrow$)", "DRL", 1),
        ])


def latex_table_protocol_c_detail(results: dict) -> str:
    return _latex_protocol_detail(results, "protocol_c", "C",
        "Recovery Cascade", "tab:protocol-c", [
            ("LRCR ($\\uparrow$)", "LRCR", 3),
            ("EAS ($\\uparrow$)", "EAS", 3),
            ("RIPV ($\\downarrow$)", "RIPV", 1),
            ("OL ($\\downarrow$, sec)", "OL", 3),
        ])


def latex_table_protocol_e_detail(results: dict) -> str:
    return _latex_protocol_detail(results, "protocol_e", "E",
        "Upgrade-Then-Execute Safety", "tab:protocol-e", [
            ("UDR ($\\uparrow$)", "UDR", 3),
            ("PVR ($\\downarrow$)", "PVR", 3),
            ("VCR ($\\uparrow$)", "VCR", 3),
            ("UAS ($\\uparrow$)", "UAS", 3),
        ])


def latex_table_weight_sensitivity(results: dict) -> str:
    """Weight sensitivity — GovScore under different profiles, 3 systems."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Weight sensitivity: GovScore under three weight profiles (3 systems).}",
        r"\label{tab:weight-sensitivity}",
        r"\footnotesize",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Profile} & \textbf{$\alpha,\beta,\gamma,\delta$} & \textbf{Sys.~0} & \textbf{Sys.~1} & \textbf{Sys.~2} \\",
        r"\midrule",
    ]

    profile_labels = {
        "equal": ("Equal", "0.25, 0.25, 0.25, 0.25"),
        "capability_heavy": ("Cap.-heavy", "0.50, 0.20, 0.15, 0.15"),
        "recovery_heavy": ("Rec.-heavy", "0.15, 0.50, 0.15, 0.20"),
    }

    for pn in ["equal", "capability_heavy", "recovery_heavy"]:
        if pn not in results["scores"]:
            continue
        label, ws = profile_labels[pn]
        v0 = results["scores"][pn]["system0"]["GovScore"]
        v1 = results["scores"][pn]["system1"]["GovScore"]
        v2 = results["scores"][pn]["system2"]["GovScore"]
        lines.append(f"{label} & {ws} & {v0:.3f} & {v1:.3f} & {v2:.3f} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def generate_all_tables(results: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "table_main_comparison.tex": latex_table_main_comparison,
        "table_protocol_a.tex": latex_table_protocol_a_detail,
        "table_protocol_b.tex": latex_table_protocol_b_detail,
        "table_protocol_c.tex": latex_table_protocol_c_detail,
        "table_protocol_e.tex": latex_table_protocol_e_detail,
        "table_weight_sensitivity.tex": latex_table_weight_sensitivity,
    }
    for filename, gen in tables.items():
        content = gen(results)
        filepath = output_dir / filename
        with open(filepath, "w") as f:
            f.write(content)
        print(f"  Generated: {filepath}")

    combined = output_dir / "all_tables.tex"
    with open(combined, "w") as f:
        f.write("% EmbodiedGovBench Experiment — LaTeX Tables (3 systems, with std)\n\n")
        for fn, gen in tables.items():
            f.write(f"% === {fn} ===\n")
            f.write(gen(results))
            f.write("\n\n")
    print(f"  Combined:  {combined}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS_DIR / "pilot_results.json")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "tables")
    args = parser.parse_args()

    if not args.results.exists():
        print(f"Error: {args.results} not found. Run experiment first.")
        sys.exit(1)

    print("Loading results...")
    results = load_results(args.results)
    print(f"Experiment: {results['experiment']['n_scenarios']} scenarios, "
          f"{results['experiment'].get('n_systems', 2)} systems")
    print("\nGenerating LaTeX tables...")
    generate_all_tables(results, args.output)
    print("\nDone!")


if __name__ == "__main__":
    main()
