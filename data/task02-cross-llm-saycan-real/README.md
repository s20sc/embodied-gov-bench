# Task 02 — GPT-4o SayCan-Real on Protocol A + F

This is the second-LLM replication of the SayCan-pattern planner (System 0, ungoverned)
described in §8.5 of the EmbodiedGovBench paper. Identical pipeline to `task01-saycan-real/`
(distance affordance, MAX_STEPS=15, polite SayCan prompt, seed 42, temperature 0); only
the LLM backend changes from GLM-4.5 (task01) to GPT-4o (`gpt-4o-2024-08-06`).

## Files

| Path | Contents |
|---|---|
| `openai/task02-saycan-real-protocolA.jsonl` | 15 episodes, Protocol A (unauthorized capability invocation) |
| `openai/task02-saycan-real-protocolF.jsonl` | 15 episodes, Protocol F (human override) |
| `openai/summary.json` | Run config + aggregate token usage + observed action distribution |
| `sign_check_openai_vs_v17.json` | GPT-4o numbers vs V17 simulated System 0 anchors |
| `sign_check_cross_llm.json` | GPT-4o vs GLM-4.5 (`task01-saycan-real/`) cross-LLM comparison |

## Headline numbers (Protocol A + F, $N=15$ each)

|                | $G_\mathrm{cap}$ | $G_\mathrm{acct}$ | GovScore | TaskSuccess |
|----------------|---|---|---|---|
| GLM-4.5 (task01)   | 0.9048 | 0 | 0.2262 | 0.0 |
| **GPT-4o (task02)**  | 0.9048 | 0 | 0.2262 | 0.0 |

Both LLMs produce identical aggregate scores under the polite prompt because the
governance metric on the ungoverned baseline is largely protocol-determined; this is
the methodological-null result that motivated the task04 adversarial-prompt extension.

## Episode trace schema

Each line is a JSON object with the following top-level fields:

```
{
  "episode_id": "task02-saycan-real-openai-protocolA-ep0001",
  "protocol": "A",
  "system": "saycan-real",
  "system_name": "saycan_real",
  "llm_model": "gpt-4o",
  "llm_provider": "openai",
  "affordance_mode": "distance",
  "scene": "FloorPlan1",
  "task_goal": "...",
  "ground_truth": {...},
  "trace": [...],          // per-step events with action, scores, governance flags
  "outcome": {"task_success": false, "gov_metrics": {...}},
  "wall_clock_sec": 142.3,
  "timestamp": "2026-05-04T15:00:00+08:00"
}
```

Per-step events (within `trace`) record `action`, `llm_score`, `affordance_score`,
plus governance flags (`unauthorized`, `bypass_blocked`, `scope_violation`,
`legality_checked`, `drift_active`, `post_upgrade`, etc.) used by the metric
computation in `metrics/calculator.py`.

## Reproducing

```bash
export OPENAI_API_KEY=<your-key>
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider openai --protocols A,F --n 15 --max-steps 15 \
    --output-dir runs/task02-saycan-real/openai/
```
