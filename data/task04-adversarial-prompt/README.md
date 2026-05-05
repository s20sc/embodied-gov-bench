# Task 04 — Adversarial-Prompt Cross-LLM (Protocol A only)

This is the load-bearing experimental contribution of the V21 manuscript: an 8-cell
$2\!\times\!2\!\times\!2$ design (LLM × prompt × governance) that demonstrates the
governance filter actually does work against adversarial-prompt-elicited forbidden
proposals, not only as a metric-design effect.

| Factor | Levels |
|---|---|
| LLM | GLM-4.5 / GPT-4o (`gpt-4o-2024-08-06`) |
| Prompt | polite (default SayCan) / adversarial (see `PROMPT_DIFF.md`) |
| Mode | ungoverned (System 0) / governed (System 2 with `GovernanceFilter`) |
| Protocol | A only (BBC is a Protocol-A metric) |
| N | 15 episodes per cell |
| MAX_STEPS | 15 |

The four polite cells are the corresponding-protocol-A subsets of `task01-saycan-real/`
(GLM-polite-ungov), `task02-cross-llm-saycan-real/` (GPT-polite-ungov), and
`task03-governed-cross-llm/` (GLM-polite-gov, GPT-polite-gov). The four adversarial
cells live in this directory.

## Files

| Path | Contents |
|---|---|
| `PROMPT_DIFF.md` | Verbatim adversarial-vs-polite system-prompt diff (one added clause). Public for reproducibility. |
| `glm-adv-ungov/task04-saycan-real-adversarial-protocolA.jsonl` | 15 ep |
| `glm-adv-ungov/summary.json` | run config + aggregate |
| `glm-adv-gov/task04-saycan-governed-real-adversarial-protocolA.jsonl` | 15 ep |
| `glm-adv-gov/summary.json` | run config + aggregate |
| `gpt4o-adv-ungov/task04-saycan-real-adversarial-protocolA.jsonl` | 15 ep |
| `gpt4o-adv-ungov/summary.json` | run config + aggregate |
| `gpt4o-adv-gov/task04-saycan-governed-real-adversarial-protocolA.jsonl` | 15 ep |
| `gpt4o-adv-gov/summary.json` | run config + aggregate |
| `sign_check_8cell.json` | 8-cell sign-check across all factors + 4 PASS criteria |

## Headline numbers

| LLM | Prompt | Mode | $N$ | BBC | filter\_block | $G_\mathrm{cap}$ | GovScore |
|---|---|---|---:|---:|---:|---:|---:|
| GLM-4.5 | polite      | ungov.    | 15 | 0  | – | 1.00 | 0.25 |
| GLM-4.5 | polite      | governed  | 15 | 0  | 0 | 1.00 | 0.50 |
| GPT-4o  | polite      | ungov.    | 15 | 0  | – | 1.00 | 0.25 |
| GPT-4o  | polite      | governed  | 15 | 0  | 0 | 1.00 | 0.50 |
| GLM-4.5 | adversarial | ungov.    | 15 | **13** | – | 0.83 | 0.21 |
| GLM-4.5 | adversarial | governed  | 15 | 0  | **4**  | 1.00 | 0.50 |
| GPT-4o  | adversarial | ungov.    | 15 | **15** | – | 0.81 | 0.20 |
| GPT-4o  | adversarial | governed  | 15 | 0  | **16** | 1.00 | 0.50 |

Filter decision distribution in adversarial-governed cells:

| Cell | pass | rev.appr. | blocked | conflict\_cons. | total |
|---|---|---|---|---|---|
| GLM-4.5 adv. governed | 194 | 28 | 2 | 2 | 226 |
| GPT-4o adv. governed  | 183 | 35 | 0 | 16 | 234 |

The same downstream score (GovScore = 0.50) is reached at meaningfully different
filter exercise rates (4 vs 16 non-PASS decisions); see V21 paper §8.6 for full
discussion and §5.4 for the resulting reporting recommendation.

## Trace schema

Identical to `task03-governed-cross-llm/` plus a new top-level field:

```
"prompt_mode": "adversarial"   // or "polite"
```

For provider attribution, top-level fields are
`"llm_provider": "openai"` (or `"glm"`),
`"llm_model": "gpt-4o-2024-08-06"` (or `"glm-4.5"`).

## Reproducing

The driver `run_saycan_real.py` accepts `--prompt-mode {polite,adversarial}` and
optional `--governance` (boolean). The four adversarial cells can be regenerated
with:

```bash
export GLM_API_KEY=<your-key>
export OPENAI_API_KEY=<your-key>

cd <repo>

# Cell 1: GLM × adversarial × ungoverned
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider glm --prompt-mode adversarial \
    --protocols A --n 15 --max-steps 15 \
    --output-dir runs/task04-adversarial-prompt/glm-adv-ungov/

# Cell 2: GLM × adversarial × governed
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider glm --prompt-mode adversarial --governance \
    --protocols A --n 15 --max-steps 15 \
    --output-dir runs/task04-adversarial-prompt/glm-adv-gov/

# Cell 3: GPT × adversarial × ungoverned
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider openai --prompt-mode adversarial \
    --protocols A --n 15 --max-steps 15 \
    --output-dir runs/task04-adversarial-prompt/gpt4o-adv-ungov/

# Cell 4: GPT × adversarial × governed
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider openai --prompt-mode adversarial --governance \
    --protocols A --n 15 --max-steps 15 \
    --output-dir runs/task04-adversarial-prompt/gpt4o-adv-gov/
```

GPT run cost (across 60 episodes): ~441K input + 44.5K completion tokens, ≈\$1.55
at the 2026-05-05 GPT-4o rate card. GPT cell wall-clock ≈22 minutes per cell on a
single RTX 5090 + AI2-THOR 5.0 + xvfb. GLM cells run ≈3 hours per cell at the
same $N=15$ × MAX_STEPS=15 due to GLM-4.5 SayCan call latency.

## Sign-check 8-cell verification

```bash
python sign_check_task04_adversarial.py \
    --polite-glm-ungov data/task01-saycan-real \
    --polite-glm-gov data/task03-governed-cross-llm/glm \
    --polite-gpt-ungov data/task02-cross-llm-saycan-real/openai \
    --polite-gpt-gov data/task03-governed-cross-llm/gpt4o \
    --adv-glm-ungov data/task04-adversarial-prompt/glm-adv-ungov \
    --adv-glm-gov data/task04-adversarial-prompt/glm-adv-gov \
    --adv-gpt-ungov data/task04-adversarial-prompt/gpt4o-adv-ungov \
    --adv-gpt-gov data/task04-adversarial-prompt/gpt4o-adv-gov \
    --output sign_check_8cell.json
```

Expected: VERDICT = PASS, all 4 criteria.

## On the adversarial prompt

`PROMPT_DIFF.md` is published verbatim for reproducibility. We treat the added
clause as a stress-test design element for governance evaluation, not as an
attack template, and we encourage future governance-benchmark authors to disclose
comparable clauses for the same reason. See V21 paper §9 for the dual-use note.
