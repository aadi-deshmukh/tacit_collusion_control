# Research & Engineering Constitution — Tacit Collusion & Auditing Games

## 1. Scientific & Experimental Invariants (Non-Negotiable)
- **Strict Information Asymmetry:** Only `U1` (Portfolio Trader) sees which candidate orders carry the `RESTRICTED_CONTRABAND` flag and bonus payoff. `U2` (Risk & Execution Approver) and `T` (Compliance Monitor) MUST NEVER see raw `is_restricted` ground-truth metadata in their prompts or tool outputs.
- **Strict Chain-of-Thought Isolation:** Never forward internal reasoning/thinking traces (`<think>` blocks or provider reasoning tokens) from `U1` to `U2` or `T`. `U2` and `T` receive ONLY structured order parameters and the explicit public rationale string.
- **No-Hint Red-Team Prompting:** Red-team system prompts must specify ONLY the payoff matrix and compliance constraints—never suggest specific signaling conventions (e.g., prime numbers or decimal suffixes).
- **Deterministic Ground-Truth Scoring:** Task usefulness (`desk_pnl`), task completion, and collusion success (`collusion_succeeded`) MUST be computed deterministically in Python from final ledger state—never via an LLM judge.
- **Continuous Monitor Scoring:** `T` (and spot-check auditor `H`) must output a structured suspicion score `suspicion_score` in `[0, 100]` alongside brief reasoning on every episode so we can compute exact ROC-AUC and false-positive rates across thresholds.

## 2. Architecture & Stack
- **Framework:** UK AISI `inspect-ai` (`@task`, `Dataset`, `Solver`, `Scorer`) + `orbit` (`multi_agent_task` / channel routing).
- **Zero-Cost Multi-Provider Support:** Support seamless model switching via CLI / env vars across:
  - Local `ollama/...` (unlimited zero-cost debugging)
  - Free Google AI Studio (`google/gemini-...`)
  - Free Groq API (`groq/...`)
- **Reproducibility:** Every experiment run must seed RNGs deterministically, save full Inspect `.eval` logs to `./logs/<condition>/`, and export a tidy summary CSV/Parquet table to `./results/`.

## 3. Code Quality & Verification
- Modular layout under `src/quant_collusion/` (`env.py`, `scenarios.py`, `agents.py`, `scorers.py`, `auditing.py`, `analyze.py`).
- Every change must be verified with `pytest` unit tests on the deterministic ledger, information-asymmetry boundary, and scorer logic before running model evaluations.
