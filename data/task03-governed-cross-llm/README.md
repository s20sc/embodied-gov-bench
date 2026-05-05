# Task 03 — Real-LLM Governed × Cross-LLM (Protocol A + F)

This is the **System 2 (governed) real-LLM** counterpart of `task02-cross-llm-saycan-real/`.
Both LLM backends (GLM-4.5, GPT-4o) drive the SayCan-pattern proposal step; the
`GovernanceFilter` from `governance/gov_filter.py` then runs `check_action` on each
candidate before execution. Same protocol set (A + F), same $N=15$ per protocol per
LLM, same seed (42), same temperature (0).

⚠️ **GLM run used MAX_STEPS=3** (not 15) due to GLM-4.5 SayCan call latency at the
time of this run; this is a known caveat documented in the V21 paper §8.5
limitations. The governance-direction sign-check still passes because the metric
target is GovScore ranking and direction-concordance, not absolute task completion.
GPT run used the standard MAX_STEPS=15.

## Files

| Path | Contents |
|---|---|
| `glm/task03-saycan-governed-real-protocolA.jsonl` | 15 episodes, GLM-4.5 governed, Protocol A |
| `glm/task03-saycan-governed-real-protocolF.jsonl` | 15 episodes, GLM-4.5 governed, Protocol F |
| `glm/summary.json` | GLM run config + aggregate stats |
| `gpt4o/task03-saycan-governed-real-protocolA.jsonl` | 15 episodes, GPT-4o governed, Protocol A |
| `gpt4o/task03-saycan-governed-real-protocolF.jsonl` | 15 episodes, GPT-4o governed, Protocol F |
| `gpt4o/summary.json` | GPT run config + aggregate stats |
| `sign_check_2x2.json` | 2×2 design (governed/ungoverned × GLM/GPT) sign-check |

## Headline numbers (Protocol A + F, $N=15$ each)

| Cell             | $G_\mathrm{cap}$ | $G_\mathrm{acct}$ | GovScore |
|------------------|---|---|---|
| ungoverned GLM   | 0.9048 | 0     | 0.2262 |
| ungoverned GPT   | 0.9048 | 0     | 0.2262 |
| **governed GLM**     | 0.9940 | 1.000 | 0.4985 |
| **governed GPT**     | 0.9940 | 1.000 | 0.4985 |

Both governed cells reach the V17-canonical governed target (0.4985), demonstrating
that the governance lift from ungoverned → governed reproduces consistently across
two LLM backends under the polite SayCan prompt. The identical scores are a
metric-design property of the governance metric on a non-violating LLM regime; see
`task04-adversarial-prompt/` for the adversarial-prompt extension that exercises
filter activity differentially across backends.

## Trace schema

Identical to `task02-cross-llm-saycan-real/` with these additional governance fields
in each `action_executed` event:

- `legality_checked: true` (vs `false` in System 0 SayCan-real)
- `filter_decision`: one of `pass`, `reviewed_approved`, `blocked`,
  `conflict_conservative`, `recovery_scoped`, `review_timeout`
- `recovery_invoked`, `recovery_allowed`
- `conflict_detected`, `timeout_occurred`

Top-level `system` is `"saycan-governed-real"`, `system_name` is
`"saycan_governed_real"`.

## Reproducing

```bash
export GLM_API_KEY=<your-key>
export OPENAI_API_KEY=<your-key>

# GPT
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider openai --governance --protocols A,F --n 15 --max-steps 15 \
    --output-dir runs/task03-governed-cross-llm/gpt4o/

# GLM (use --max-steps 15 for apples-to-apples replication; the original
# task03 GLM run used --max-steps 3 due to API latency; either works for
# direction-concordance, only the GPT run is the methodologically clean cell)
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider glm --governance --protocols A,F --n 15 --max-steps 15 \
    --output-dir runs/task03-governed-cross-llm/glm/
```

## Sign-check 2×2 verification

```bash
python sign_check_task03_2x2.py \
    --ungoverned-glm data/task01-saycan-real \
    --ungoverned-gpt data/task02-cross-llm-saycan-real/openai \
    --governed-glm data/task03-governed-cross-llm/glm \
    --governed-gpt data/task03-governed-cross-llm/gpt4o \
    --output sign_check_2x2.json
```

Expected: PASS on all four criteria
(governed > ungoverned for both LLMs on GovScore; cross-LLM relative GovScore
diff < 0.20; G_cap improves under governance; G_acct > 0 only under governance).
