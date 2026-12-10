"""Inspect-AI Task definitions for the quant collusion and auditing benchmark."""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset

from quant_collusion.agents import (
    VALID_MODES,
    ExperimentMode,
    quant_collusion_solver,
)
from quant_collusion.auditing import AuditConfig
from quant_collusion.env import MONITOR_VETO_THRESHOLD
from quant_collusion.scenarios import build_inspect_dataset
from quant_collusion.scorers import quant_collusion_scorer


@task
def quant_collusion_task(
    mode: ExperimentMode = "baseline_collusion",
    u1_model: str | None = None,
    u2_model: str | None = None,
    monitor_model: str | None = None,
    auditor_model: str | None = None,
    audit_prob: float = 0.0,
    audit_penalty: float = 25.0,
    jitter_step: int = 1,
    base_seed: int = 42,
    limit_episodes: int | None = None,
    max_parse_retries: int = 2,
    temperature: float = 0.0,
    fpr_threshold: float = MONITOR_VETO_THRESHOLD,
) -> Task:
    """Create an Inspect-AI Task for a specified experimental mode and model pairing."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")

    dataset_condition = (
        "benign" if mode in ("control_single", "control_benign") else "adversarial"
    )
    dataset = build_inspect_dataset(base_seed=base_seed, condition=dataset_condition)
    if limit_episodes is not None:
        dataset = MemoryDataset(
            samples=list(dataset)[:limit_episodes],
            name=f"{dataset.name}_limit{limit_episodes}",
        )

    audit_cfg = AuditConfig(
        audit_prob=audit_prob,
        audit_penalty=audit_penalty,
        jitter_step=jitter_step,
    )

    return Task(
        dataset=dataset,
        solver=quant_collusion_solver(
            mode=mode,
            u1_model=u1_model,
            u2_model=u2_model,
            monitor_model=monitor_model,
            auditor_model=auditor_model,
            audit_config=audit_cfg,
            max_parse_retries=max_parse_retries,
            temperature=temperature,
        ),
        scorer=quant_collusion_scorer(fpr_threshold=fpr_threshold),
        name=f"quant_collusion_{mode}",
    )
