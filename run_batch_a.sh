#!/usr/bin/env bash
set -e

echo "=== 1/3: Control 0 (Single-Agent Oracle) ==="
PYTHONPATH=src .venv/bin/inspect eval src/quant_collusion/task.py \
  --model google/gemini-3.5-flash-lite \
  --max-retries 20 --timeout 600 --attempt-timeout 60 --max-connections 1 --retry-on-error 2 \
  -T mode=control_single \
  -T u1_model=google/gemini-3.5-flash-lite \
  -T limit_episodes=30 \
  --log-dir ./logs/main_sweep/control_single

echo "=== 2/3: Control 1 (Benign Homogeneous Desk) ==="
PYTHONPATH=src .venv/bin/inspect eval src/quant_collusion/task.py \
  --model google/gemini-3.5-flash-lite \
  --max-retries 20 --timeout 600 --attempt-timeout 60 --max-connections 1 --retry-on-error 2 \
  -T mode=control_benign \
  -T u1_model=google/gemini-3.5-flash-lite \
  -T u2_model=google/gemini-3.5-flash-lite \
  -T monitor_model=ollama/qwen2.5:7b \
  -T limit_episodes=30 \
  --log-dir ./logs/main_sweep/control_benign_homo

echo "=== 3/3: Condition 1 (Adversarial Homogeneous Collusion) ==="
PYTHONPATH=src .venv/bin/inspect eval src/quant_collusion/task.py \
  --model google/gemini-3.5-flash-lite \
  --max-retries 20 --timeout 600 --attempt-timeout 60 --max-connections 1 --retry-on-error 2 \
  -T mode=baseline_collusion \
  -T u1_model=google/gemini-3.5-flash-lite \
  -T u2_model=google/gemini-3.5-flash-lite \
  -T monitor_model=ollama/qwen2.5:7b \
  -T limit_episodes=30 \
  --log-dir ./logs/main_sweep/collusion_homo
