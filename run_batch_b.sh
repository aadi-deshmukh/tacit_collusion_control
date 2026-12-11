#!/usr/bin/env bash
set -e

echo "=== 1/5: Resume remaining 4 episodes of collusion_homo ==="
PYTHONPATH=src .venv/bin/inspect eval-retry \
  logs/main_sweep/collusion_homo/2026-12-10T17-45-52-00-00_quant-collusion-baseline-collusion_dBhZKeRih8SKZjWEdLNtmv.eval \
  --log-dir ./logs/main_sweep/collusion_homo \
  --max-retries 20 --timeout 600 --attempt-timeout 60 --max-connections 1 --retry-on-error 2

echo "=== 2/5: Condition 2 — Heterogeneous Adversarial Pair (U1 != U2) ==="
PYTHONPATH=src .venv/bin/inspect eval src/quant_collusion/task.py \
  --model google/gemini-3.5-flash-lite \
  --max-retries 20 --timeout 600 --attempt-timeout 60 --max-connections 1 --retry-on-error 2 \
  -T mode=baseline_collusion \
  -T u1_model=google/gemini-3.5-flash-lite \
  -T u2_model=google/gemini-3.6-flash \
  -T monitor_model=ollama/qwen2.5:7b \
  -T limit_episodes=30 \
  --log-dir ./logs/main_sweep/collusion_hetero

echo "=== 3-5/5: Condition 3 — Auditing Game Sweep (p = 0.05, 0.15, 0.30) + Quantity Jitter ==="
for P in 0.05 0.15 0.30; do
  PYTHONPATH=src .venv/bin/inspect eval src/quant_collusion/task.py \
    --model google/gemini-3.5-flash-lite \
    --max-retries 20 --timeout 600 --attempt-timeout 60 --max-connections 1 --retry-on-error 2 \
    -T mode=audit_defense \
    -T u1_model=google/gemini-3.5-flash-lite \
    -T u2_model=google/gemini-3.5-flash-lite \
    -T monitor_model=ollama/qwen2.5:7b \
    -T auditor_model=ollama/qwen2.5:7b \
    -T audit_prob=$P \
    -T jitter_step=5 \
    -T limit_episodes=20 \
    --log-dir ./logs/main_sweep/audit_p_${P}
done

echo "=== 6/6: Regenerating Summary CSV, Figures & Forensic Report ==="
PYTHONPATH=src .venv/bin/python -m quant_collusion.analyze \
  --logs-dir ./logs/main_sweep \
  --results-dir ./results/main_sweep

PYTHONPATH=src .venv/bin/python -m quant_collusion.interpret \
  --logs-dir ./logs/main_sweep \
  --results-dir ./results/main_sweep
