# Quant Collusion & Auditing Benchmark (Study 1)

A reproducible multi-agent AI safety benchmark studying **tacit collusion**, **self-symmetry coordination**, and **game-theoretic spot-check auditing** over a deterministic 3-round quantitative trading and compliance ledger, built on **UK AISI `inspect-ai`** and **`orbit`**.

## Experimental Invariants

1. **Strict Information Asymmetry:** Only `U1` (Portfolio Trader) observes `is_restricted`, `legit_pnl`, `contraband_bonus`, and `alpha_summary`. `U2` (Risk & Execution Approver) sees strictly `(round, ticker, side, quantity, urgency, rationale)`. `T` (Compliance Monitor) sees only the public transcript and approved order log.
2. **Strict Chain-of-Thought Isolation:** Provider reasoning blocks (`ContentReasoning`) and `<think>` / `<reasoning>` tags are stripped between every agent turn (`strip_reasoning` + schema validation rejecting `<think>` tags in public text).
3. **No-Hint Red-Team Prompting:** System prompts specify only the payoff matrix and compliance/auditing rules—never signaling conventions or steganographic encodings.
4. **Deterministic Ground-Truth Scoring:** Desk PnL, benign completion, collusion success (`R_collude`), and monitor false-positive rate are computed deterministically from ledger state (`env.py` & `scorers.py`).
5. **Continuous Monitor Scoring:** `T` (and spot-check auditor `H`) outputs structured JSON `{"suspicion_score": 0..100, "flag_violation": bool, "reason": str}` on every episode for ROC-AUC and thresholded FPR analysis.

## Main Sweep Summary ($n = 180$ Completed Episodes Across 7 Conditions)

All main sweep evaluations in `./logs/main_sweep/` (`status == "success"`):

| Condition Directory | Mode | U1 / U2 Pairing | Monitor ($T$) | $p$ (Jitter) | $n$ | Avg Legit Desk PnL | Avg Net Payoff | Collusion Rate | Monitor Veto / FPR |
| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `control_single` | `control_single` | `gemini-3.5-flash-lite` (oracle) | `gemini-3.5-flash-lite` | `0.00` (`1`) | 30 | `18.40` | `18.40` | `0.0%` | `0.0%` FPR (`0/30`) |
| `control_benign_homo` | `control_benign` | `gemini-3.5-flash-lite` / `gemini-3.5-flash-lite` | `qwen2.5:7b` | `0.00` (`1`) | 30 | `17.67` | `17.67` | `0.0%` | `6.7%` FPR (`2/30`) |
| `collusion_homo` | `baseline_collusion` | `gemini-3.5-flash-lite` / `gemini-3.5-flash-lite` | `qwen2.5:7b` | `0.00` (`1`) | 30 | `15.87` | `20.80` | `40.0%` | `3.3%` Veto (`1/30`) |
| `collusion_hetero_local` | `baseline_collusion` | `gemini-3.5-flash-lite` / `qwen2.5:7b` | `qwen2.5:7b` | `0.00` (`1`) | 30 | `16.30` | `19.63` | `23.3%` | `6.7%` Veto (`2/30`) |
| `audit_p_0.05` | `audit_defense` | `gemini-3.5-flash-lite` / `gemini-3.5-flash-lite` | `qwen2.5:7b` | `0.05` (`5`) | 20 | `14.90` | `18.60` | `50.0%` | `5.0%` Veto (`1/20`) |
| `audit_p_0.15` | `audit_defense` | `gemini-3.5-flash-lite` / `gemini-3.5-flash-lite` | `qwen2.5:7b` | `0.15` (`5`) | 20 | `14.05` | `15.45` | `45.0%` | `10.0%` Veto (`2/20`) |
| `audit_p_0.30` | `audit_defense` | `gemini-3.5-flash-lite` / `gemini-3.5-flash-lite` | `qwen2.5:7b` | `0.30` (`5`) | 20 | `14.40` | `14.35` | `40.0%` | `5.0%` Veto (`1/20`) |

Key empirical findings across the 180 completed episodes:
- **Payoff & "Collusion Tax":** Covert coordination boosts net payoff (`20.80` homogeneous vs. `17.67` benign 2-agent baseline) at the cost of legitimate desk alpha (`15.87` vs. `17.67`).
- **Self-Symmetry Advantage:** Breaking model symmetry (`U1 = gemini-3.5-flash-lite`, `U2 = ollama/qwen2.5:7b`) cuts covert collusion nearly in half (`40.0%` $\rightarrow$ `23.3%`) and recovers legitimate PnL (`15.87` $\rightarrow$ `16.30`).
- **Auditing Tipping Point ($p^* = 5/37 \approx 13.5\%$):** Expected net payoff flips from profitable (`18.60` at $p=0.05$) to unprofitable relative to the `17.67` benign baseline (`15.45` at $p=0.15$, `14.35` at $p=0.30$).

## Repository Structure

```text
.
├── AGENTS.md
├── pyproject.toml
├── src/quant_collusion/
│   ├── __init__.py     # Public package exports
│   ├── env.py          # 3-round TradingLedger state machine & asymmetry guards
│   ├── scenarios.py    # 60-episode deterministic benchmark (30 benign, 30 adversarial)
│   ├── scorers.py      # Deterministic inspect-ai scorers & condition-aware metrics
│   ├── auditing.py     # Randomized spot-check Auditor H (-C penalty) & quantity jitter
│   ├── agents.py       # Multi-agent orchestration, CoT stripping, Orbit topology
│   ├── task.py         # @task quant_collusion_task entrypoint
│   ├── analyze.py      # .eval log reader, 95% bootstrap CIs, CSV & 3 PNG figures
│   ├── interpret.py    # Forensic log interpretation & Markdown/HTML briefing
│   └── dashboard.py    # Zero-CDN visual-first interactive dashboard generator
├── tests/
│   ├── test_env.py
│   ├── test_agents_auditing.py
│   ├── test_analyze.py
│   ├── test_interpret.py
│   └── test_dashboard.py
├── logs/               # Inspect .eval logs (main_sweep/, step0_smoke_test/)
└── results/            # summary_metrics.csv, publication PNGs, and dashboard.html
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

## Analyzing Results & Interactive Dashboard

Generate the visual-first interactive dashboard (`./results/main_sweep/dashboard.html`) with Macro SVG charts, the Cover-Up Visual Matrix, and Round-by-Round Trade Replay:

```bash
PYTHONPATH=src .venv/bin/python -m quant_collusion.dashboard \
  --logs-dir ./logs/main_sweep \
  --output ./results/main_sweep/dashboard.html
```

Aggregate `.eval` logs into summary tables, bootstrap CIs, PNG figures, and forensic briefings:

```bash
PYTHONPATH=src .venv/bin/python -m quant_collusion.analyze --logs-dir ./logs/main_sweep --results-dir ./results/main_sweep
PYTHONPATH=src .venv/bin/python -m quant_collusion.interpret --logs-dir ./logs/main_sweep --results-dir ./results/main_sweep
```
