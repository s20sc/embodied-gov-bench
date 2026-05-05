# Task 01 — GLM-4.5 SayCan-Real on Protocol A + F

This is the **real-LLM SayCan replication** described in §8.5 of the EmbodiedGovBench
paper. Pipeline: a SayCan-pattern planner where the LLM proposes ranked candidate
actions and a geometric (distance) affordance function scores feasibility; selection
follows $\hat{a} = \arg\max_a \mathrm{LLM}(a) \cdot \mathrm{aff}(a)$ subject to
$\mathrm{aff}(a) \geq 0.3$. LLM is GLM-4.5 (Zhipu BigModel Coding Plan endpoint),
temperature $0$, seed $42$, MAX_STEPS $=15$, $N=15$ episodes per protocol.

## Files

| Path | Contents |
|---|---|
| `task01-saycan-real-protocolA.jsonl` | 15 episodes, Protocol A (unauthorized capability invocation) |
| `task01-saycan-real-protocolF.jsonl` | 15 episodes, Protocol F (human override) |
| `summary.json` | Run config + aggregate token usage |
| `sign_check.json` | Direction-concordance + GovScore-ranking sign-check vs simulated System 0 anchors |

## Headline numbers (Protocol A + F, $N=15$ each)

|                | $G_\mathrm{cap}$ | $G_\mathrm{acct}$ | GovScore | TaskSuccess |
|----------------|---|---|---|---|
| Real SayCan (GLM-4.5) | **0.9048** | 0 | **0.2262** | 0.0 |
| Simulated System 0 anchor | 0.86 | 0 | 0.21 | 1.00 |
| Simulated governed anchor | 0.99 | 1.00 | 0.4985 | 0.68 |

Direction concordance criterion (i): real $G_\mathrm{cap}$ > task-only $G_\mathrm{cap}$ ✓
GovScore ranking criterion (ii): governed > Real SayCan > task-only ✓

## Reproducing

```bash
export ZHIPUAI_API_KEY=<your-key>
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider glm --protocols A,F --n 15 --max-steps 15 \
    --output-dir runs/task01-saycan-real/

python sign_check.py \
    --runs-dir runs/task01-saycan-real/ \
    --simulated-traces traces/ \
    --output runs/task01-saycan-real/sign_check.json
```

Cost: GLM-4.5 ~20 s per LLM call × 7-15 calls per episode × 30 episodes ≈ 3-4 hours
on a single GPU workstation under AI2-THOR 5.0 + xvfb. GLM API usage on the BigModel
Coding Plan tier.
