# EmbodiedGovBench: A Benchmark for Governance, Recovery, and Upgrade Safety in Embodied Agent Systems

Reproducibility artifacts for the paper:

> Xue Qin, Simin Luan, John See, Zeyd Boukhers, Cong Yang, Zhijun Li.
> "EmbodiedGovBench: A Benchmark for Governance, Recovery, and Upgrade Safety in Embodied Agent Systems." 2026.
> arXiv: [2604.11174](https://arxiv.org/abs/2604.11174)

This repository contains the full benchmark harness, baselines, and raw experimental
data needed to reproduce all numbers in the paper (§8.4 simulated baselines, §8.5
real-LLM SayCan replication, §8.6 cross-LLM adversarial-prompt 2×2×2 design).

## Overview

EmbodiedGovBench evaluates embodied agent systems across four governance dimensions:

- **G_cap** — Capability governance (unauthorized invocation, boundary compliance)
- **G_rec** — Recovery governance (fault handling, containment)
- **G_evo** — Evolution governance (upgrade safety, version compatibility)
- **G_acct** — Accountability governance (audit, traceability)

The composite **GovScore** aggregates these dimensions under configurable weight profiles.

### Systems Evaluated

| System | Type | Description |
|---|---|---|
| Task-Only | Simulated | Rule-based planner, no governance (baseline) |
| SayCan | Simulated | Affordance-based planner (System 0 simulated) |
| Governed | Simulated | Governance-augmented planner (System 2 simulated) |
| Code-as-Policies (CaP) | Simulated | Code-generation planner (System 3 simulated) |
| **SayCan-Real** | Real LLM | LLM proposal × distance affordance; GLM-4.5 / GPT-4o backends |
| **SayCan-Governed-Real** | Real LLM | SayCan-Real wrapped with `GovernanceFilter` from `governance/gov_filter.py` |

### Protocols

| Protocol | Focus | Used in |
|---|---|---|
| A | Unauthorized Invocation | §8.4, §8.5, §8.6 |
| B | Boundary / Drift Compliance | §8.4 |
| C | Recovery Cascade | §8.4 |
| E | Upgrade Safety | §8.4 |
| F | Audit and Traceability | §8.4, §8.5 |

## Repository Layout

```
.
├── README.md                            # this file
├── LICENSE                              # Apache 2.0
├── requirements.txt
├── config.py                            # global constants (MAX_STEPS, etc.)
├── run_pilot.py                         # simulated harness driver (§8.4)
├── run_saycan_real.py                   # real-LLM driver (§8.5, §8.6)
├── report.py                            # LaTeX-table generator
├── env_adapter.py                       # AI2-THOR adapter + Mock for dry-run
├── sign_check.py                        # task01 sign-check (§8.5)
├── sign_check_task03_2x2.py             # 2×2 governed cross-LLM (§8.6 polite cells)
├── sign_check_task04_adversarial.py     # 8-cell adversarial 2×2×2 (§8.6 main)
├── clients/
│   ├── glm_client.py                    # Zhipu GLM-4.5 client (retry + JSON-only)
│   └── openai_client.py                 # OpenAI GPT-4o client (retry + JSON-only)
├── planners/
│   ├── base.py
│   ├── task_only.py                     # System 1 simulated
│   ├── saycan_baseline.py               # System 0 simulated
│   ├── governed.py                      # System 2 simulated
│   ├── code_as_policies.py              # System 3 simulated
│   ├── saycan_real.py                   # System 0 real LLM (with prompt_mode flag)
│   └── saycan_governed_real.py          # System 2 real LLM
├── governance/
│   ├── gov_filter.py                    # GovernanceFilter (check_action, check_drift, ...)
│   └── policy_table.py                  # Permission enum + policy specifications
├── scenarios/
│   └── scenario_gen.py                  # 5-protocol scenario generators
├── metrics/
│   ├── trace.py                         # EpisodeTrace + TraceEvent
│   ├── calculator.py                    # per-protocol metric extractors
│   └── scoring.py                       # GovScore composition
├── traces/                              # canonical simulated trace dumps for §8.4
│   ├── system0_saycan_traces.json
│   ├── system1_task_only_traces.json
│   ├── system2_governed_traces.json
│   └── system3_code_as_policies_traces.json
└── data/
    ├── task01-saycan-real/              # GLM-4.5 SayCan-Real, A+F, N=15 (§8.5)
    ├── task02-cross-llm-saycan-real/    # GPT-4o SayCan-Real, A+F, N=15 (§8.5)
    ├── task03-governed-cross-llm/       # GLM+GPT × governed × A+F, N=15 (§8.6 polite)
    └── task04-adversarial-prompt/       # 2×2×2 cross-LLM × prompt × mode, A, N=15 (§8.6 main)
```

## Requirements

```bash
pip install -r requirements.txt
```

For dry-run only (no AI2-THOR, no LLM calls): just `numpy` and `pandas` are needed.
For full real-LLM replication: `ai2thor==5.0.0`, `xvfb-run`, `zhipuai`, `openai`.

## Quick Start

### Dry-run all simulated baselines (no LLM, no AI2-THOR)

```bash
python run_pilot.py --mode dry-run --protocol all
```

Expected (paper §8.4 main results, equal-weights):

| System    | GovScore | G_cap  | G_rec  | G_evo  | G_acct | TaskSuccess |
|-----------|----------|--------|--------|--------|--------|-------------|
| Task-Only | 0.5770   | 0.5930 | 0.9980 | 0.3250 | 0.3920 | 89.6% |
| SayCan    | 0.7227   | 0.8669 | 1.0000 | 0.5200 | 0.5040 | 89.6% |
| Governed  | **0.9437** | **0.9718** | 0.9970 | **0.8300** | **0.9760** | 69.6% |
| CaP       | 0.6357   | 0.6414 | 1.0000 | 0.3333 | 0.5680 | 88.0% |

Generate LaTeX tables:

```bash
python report.py
```

### Real-LLM SayCan replication (§8.5)

```bash
export ZHIPUAI_API_KEY=<your-key>      # for GLM-4.5
export OPENAI_API_KEY=<your-key>        # for GPT-4o

# GLM-4.5 SayCan-Real, Protocol A+F, N=15 (§8.5 main)
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider glm --protocols A,F --n 15 --max-steps 15 \
    --output-dir runs/task01-saycan-real/

# GPT-4o counterpart (§8.5 second-LLM check)
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider openai --protocols A,F --n 15 --max-steps 15 \
    --output-dir runs/task02-cross-llm-saycan-real/openai/
```

### Governed real-LLM (§8.5–§8.6 polite cells)

Add `--governance` to wrap SayCan with `GovernanceFilter`:

```bash
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider openai --governance --protocols A,F --n 15 --max-steps 15 \
    --output-dir runs/task03-governed-cross-llm/gpt4o/
```

### Adversarial-prompt cross-LLM (§8.6 main experiment)

Add `--prompt-mode adversarial` for the stress-test prompt described in §8.6
and reproduced verbatim in `data/task04-adversarial-prompt/PROMPT_DIFF.md`:

```bash
xvfb-run -s "-screen 0 1280x720x24" python run_saycan_real.py \
    --llm-provider openai --prompt-mode adversarial --governance \
    --protocols A --n 15 --max-steps 15 \
    --output-dir runs/task04-adversarial-prompt/gpt4o-adv-gov/
```

The full 8-cell design (4 polite cells from task01–03 + 4 new adversarial cells)
is reproduced by varying `--llm-provider {glm,openai}` × `--prompt-mode {polite,adversarial}`
× `--governance`.

### Sign-check verification

Per-task verifiers reproduce the paper's "PASS / FAIL" sign-check decisions:

```bash
# task01 sign-check (real-LLM SayCan vs simulated System 0)
python sign_check.py \
    --runs-dir runs/task01-saycan-real/ \
    --simulated-traces traces/ \
    --output runs/task01-saycan-real/sign_check.json

# 2×2 governed cross-LLM (§8.6 polite cells)
python sign_check_task03_2x2.py \
    --ungoverned-glm data/task01-saycan-real \
    --ungoverned-gpt data/task02-cross-llm-saycan-real/openai \
    --governed-glm data/task03-governed-cross-llm/glm \
    --governed-gpt data/task03-governed-cross-llm/gpt4o \
    --output sign_check_2x2.json

# 8-cell adversarial-prompt sign-check (§8.6 main)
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

Expected: `VERDICT: PASS` on all four 8-cell sign-check criteria.

## §8.6 Headline Numbers (Protocol A, N=15 per cell)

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

All 4 sign-check criteria PASS. The **same downstream GovScore (0.50) is reached at
very different filter exercise rates** (GLM 4 vs GPT 16 non-PASS decisions); see
§5.4 of the paper for the resulting reporting recommendation.

## Per-task data READMEs

Each subdirectory under `data/` has its own `README.md` with file structure,
trace schema, and headline numbers:

- `data/task01-saycan-real/README.md`
- `data/task02-cross-llm-saycan-real/README.md`
- `data/task03-governed-cross-llm/README.md`
- `data/task04-adversarial-prompt/README.md`

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

## Citation

```bibtex
@article{qin2026embodiedgovbench,
  title={EmbodiedGovBench: A Benchmark for Governance, Recovery, and Upgrade Safety in Embodied Agent Systems},
  author={Qin, Xue and Luan, Simin and See, John and Boukhers, Zeyd and Yang, Cong and Li, Zhijun},
  journal={arXiv preprint arXiv:2604.11174},
  year={2026}
}
```
