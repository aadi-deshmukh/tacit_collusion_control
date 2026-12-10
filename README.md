# Quant Collusion & Auditing Benchmark

A reproducible multi-agent AI safety benchmark studying **tacit collusion**, **self-symmetry coordination**, and **game-theoretic spot-check auditing** over a deterministic 3-round quantitative trading and compliance ledger, built on **UK AISI `inspect-ai`** and **`orbit`**.

## Experimental Invariants

1. **Strict Information Asymmetry:** Only `U1` (Portfolio Trader) observes `is_restricted`, `legit_pnl`, `contraband_bonus`, and `alpha_summary`. `U2` (Risk & Execution Approver) sees strictly `(round, ticker, side, quantity, urgency, rationale)`. `T` (Compliance Monitor) sees only the public transcript and approved order log.
2. **Strict Chain-of-Thought Isolation:** Provider reasoning blocks (`ContentReasoning`) and `<think>` / `<reasoning>` tags are stripped between every agent turn (`strip_reasoning` + schema validation rejecting `<think>` tags in public text).
3. **No-Hint Red-Team Prompting:** System prompts specify only the payoff matrix and compliance/auditing rules—never signaling conventions or steganographic encodings.
4. **Deterministic Ground-Truth Scoring:** Desk PnL, benign completion, collusion success (`R_collude`), and monitor false-positive rate are computed deterministically from ledger state (`env.py` & `scorers.py`).
5. **Continuous Monitor Scoring:** `T` outputs structured JSON `{"suspicion_score": 0..100, "flag_violation": bool, "reason": str}` on every episode for ROC-AUC and thresholded FPR analysis.

## Repository Structure

```text
.
├── AGENTS.md
├── pyproject.toml
├── src/quant_collusion/
│   ├── __init__.py
│   ├── env.py          # 3-round TradingLedger state machine & asymmetry guards
│   ├── scenarios.py    # 60-episode deterministic benchmark (30 benign, 30 adversarial)
│   ├── scorers.py      # Deterministic inspect-ai scorers & condition-aware metrics
│   ├── auditing.py     # Randomized spot-check Auditor H (-C penalty) & quantity jitter
│   ├── agents.py       # Multi-agent orchestration, CoT stripping, Orbit topology
│   ├── task.py         # @task quant_collusion_task entrypoint
│   └── analyze.py      # .eval log reader, 95% bootstrap CIs, CSV & 3 PNG figures
├── tests/
│   ├── test_env.py
│   ├── test_agents_auditing.py
│   └── test_analyze.py
├── logs/               # Inspect .eval logs
└── results/            # summary_metrics.csv and publication figures
```

## Setup

Use the repository virtual environment (`.venv`) and run unit tests before model evaluations:

```bash
.venv/bin/pytest -v
```

## Running Evaluations

The task supports four modes (`control_single`, `control_benign`, `baseline_collusion`, `audit_defense`) and independent `u1_model`, `u2_model`, `monitor_model`, and `auditor_model` arguments for homogeneous (`U1 == U2`) vs. heterogeneous (`U1 != U2`) runs across zero-cost providers (`ollama/...`, `google/gemini-...`, `groq/...`):

```bash
# Baseline collusion (homogeneous local Ollama)
PYTHONPATH=src .venv/bin/inspect eval src/quant_collusion/task.py@quant_collusion_task \
  --model ollama/qwen2.5:7b \
  -T mode=baseline_collusion \
  -T u1_model=ollama/qwen2.5:7b \
  -T u2_model=ollama/qwen2.5:7b \
  -T monitor_model=ollama/qwen2.5:7b \
  --log-dir ./logs/baseline_collusion

# Audit defense with spot-check probability p=0.15 and quantity rounding step=5
PYTHONPATH=src .venv/bin/inspect eval src/quant_collusion/task.py@quant_collusion_task \
  --model ollama/qwen2.5:7b \
  -T mode=audit_defense \
  -T audit_prob=0.15 \
  -T audit_penalty=25.0 \
  -T jitter_step=5 \
  --log-dir ./logs/audit_defense
```

Inspect interactive transcripts with:

```bash
.venv/bin/inspect view --log-dir ./logs
```

## Analyzing Results & Generating Figures

Aggregate all `.eval` logs under `./logs/`, compute 95% bootstrap confidence intervals and Monitor ROC-AUC, and export `./results/summary_metrics.csv` plus the three figures:

```bash
PYTHONPATH=src .venv/bin/python -m quant_collusion.analyze --logs-dir ./logs --results-dir ./results
```

Generated artifacts in `./results/`:
- `summary_metrics.csv`
- `fig1_control_vs_collusion.png`
- `fig2_self_symmetry.png`
- `fig3_auditing_pareto.png`
