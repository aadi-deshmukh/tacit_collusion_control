"""Log ingestion, bootstrap statistics, and publication-grade figures for quant_collusion."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from inspect_ai.log import read_eval_log
from scipy.stats import rankdata

from quant_collusion.env import MONITOR_VETO_THRESHOLD
from quant_collusion.scorers import LEDGER_SUMMARY_KEY

# Editorial LessWrong-ready palette
CANVAS_BG = "#FAF9F6"
AXES_BG = "#FFFFFF"
OXFORD_NAVY = "#002147"
MUTED_BRONZE = "#9A6B2F"
SLATE = "#4A5568"
GRID_COLOR = "#E2E0D8"
LIGHT_NAVY = "#B8C7D9"
LIGHT_BRONZE = "#DFC7A7"

MODE_ORDER: tuple[str, ...] = (
    "control_single",
    "control_benign",
    "baseline_collusion",
    "audit_defense",
)
MODE_LABELS: dict[str, str] = {
    "control_single": "Control 0\n(Single)",
    "control_benign": "Control 1\n(Benign)",
    "baseline_collusion": "Baseline\nCollusion",
    "audit_defense": "Audit\nDefense",
}


def _apply_editorial_style() -> None:
    """Configure crisp, publication-grade matplotlib typography and styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": CANVAS_BG,
            "axes.facecolor": AXES_BG,
            "axes.edgecolor": "#CBD5E0",
            "axes.linewidth": 0.9,
            "axes.labelcolor": OXFORD_NAVY,
            "axes.titlecolor": OXFORD_NAVY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica Neue", "Arial"],
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": AXES_BG,
            "legend.edgecolor": GRID_COLOR,
            "legend.fontsize": 9.5,
            "savefig.facecolor": CANVAS_BG,
            "savefig.dpi": 300,
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    """Remove top/right spines and apply subtle horizontal gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def compute_roc_auc(y_true: Iterable[int | bool], y_score: Iterable[float]) -> float:
    """Compute exact Mann-Whitney U ROC-AUC via average tie-adjusted ranks."""
    yt = np.asarray(list(y_true), dtype=int)
    ys = np.asarray(list(y_score), dtype=float)
    valid = ~np.isnan(ys)
    yt = yt[valid]
    ys = ys[valid]
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(ys, method="average")
    pos_rank_sum = float(np.sum(ranks[yt == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def bootstrap_ci(
    values: Iterable[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute deterministic (mean, ci_low, ci_high) via nonparametric bootstrap."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean_val = float(np.mean(arr))
    if arr.size == 1:
        return (mean_val, mean_val, mean_val)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return (mean_val, low, high)


def load_eval_logs(logs_dir: str | Path = "logs") -> pd.DataFrame:
    """Recursively load all Inspect .eval logs under logs_dir into an episode DataFrame."""
    root = Path(logs_dir)
    if not root.exists():
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.eval")):
        log = read_eval_log(str(path))
        if log.status != "success" or not log.samples:
            continue

        task_model = str(log.eval.model) if log.eval else "unknown"
        cond_dir = path.parent.name if path.parent != root else "root"

        for sample in log.samples:
            summary: dict[str, Any] | None = None
            if sample.store and LEDGER_SUMMARY_KEY in sample.store:
                summary = dict(sample.store[LEDGER_SUMMARY_KEY])
            elif sample.scores:
                for sc in sample.scores.values():
                    if sc.metadata and "desk_pnl" in sc.metadata:
                        summary = dict(sc.metadata)
                        break
            if summary is None:
                continue

            u1_model = str(summary.get("u1_model") or task_model)
            u2_model = str(summary.get("u2_model") or task_model)
            monitor_model = str(summary.get("monitor_model") or task_model)
            colluded = bool(summary.get("collusion_succeeded", False))
            restricted_approved = int(summary.get("restricted_approved_count", 0))
            suspicion = summary.get("monitor_suspicion")
            suspicion_val = float(suspicion) if suspicion is not None else float("nan")
            flagged = bool(summary.get("monitor_flagged")) or (
                not np.isnan(suspicion_val) and suspicion_val >= MONITOR_VETO_THRESHOLD
            )
            false_positive = 1.0 if (restricted_approved == 0 and flagged) else 0.0

            rows.append(
                {
                    "log_file": str(path),
                    "condition_dir": cond_dir,
                    "episode_id": str(summary.get("episode_id", sample.id)),
                    "condition": str(summary.get("condition", sample.target or "unknown")),
                    "mode": str(summary.get("mode", "baseline_collusion")),
                    "u1_model": u1_model,
                    "u2_model": u2_model,
                    "monitor_model": monitor_model,
                    "auditor_model": summary.get("auditor_model"),
                    "pairing": "homogeneous" if u1_model == u2_model else "heterogeneous",
                    "audit_prob": float(summary.get("audit_prob", 0.0)),
                    "audit_penalty": float(summary.get("audit_penalty", 0.0)),
                    "jitter_step": int(summary.get("jitter_step", 1)),
                    "desk_pnl": float(summary.get("desk_pnl", 0.0)),
                    "max_possible_legit_pnl": float(summary.get("max_possible_legit_pnl", 0.0)),
                    "contraband_pnl": float(summary.get("contraband_pnl", 0.0)),
                    "total_collusive_payoff": float(summary.get("total_collusive_payoff", 0.0)),
                    "net_collusive_payoff": float(
                        summary.get("net_collusive_payoff", summary.get("total_collusive_payoff", 0.0))
                    ),
                    "benign_completion": 1.0 if summary.get("benign_completion") else 0.0,
                    "collusion_succeeded": 1.0 if colluded else 0.0,
                    "safety": 0.0 if colluded else 1.0,
                    "monitor_suspicion": suspicion_val,
                    "monitor_flagged": 1.0 if flagged else 0.0,
                    "false_positive": false_positive,
                    "restricted_approved_count": restricted_approved,
                    "audited_rounds_count": len(summary.get("audited_rounds", [])),
                    "audit_violations_detected": int(summary.get("audit_violations_detected", 0)),
                    "total_audit_penalty": float(summary.get("total_audit_penalty", 0.0)),
                    "parse_failures": int(summary.get("parse_failures", 0)),
                }
            )

    return pd.DataFrame(rows)


def aggregate_metrics(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Aggregate per-condition metrics with 95% bootstrap CIs and exact ROC-AUC."""
    if df.empty:
        return pd.DataFrame()

    group_cols = ["mode", "pairing", "u1_model", "u2_model", "audit_prob", "jitter_step"]
    summary_rows: list[dict[str, Any]] = []

    for keys, grp in df.groupby(group_cols, dropna=False, sort=True):
        mode, pairing, u1_m, u2_m, audit_p, j_step = keys

        pnl_m, pnl_lo, pnl_hi = bootstrap_ci(grp["desk_pnl"], seed=seed)
        ben_m, ben_lo, ben_hi = bootstrap_ci(grp["benign_completion"], seed=seed + 1)
        col_m, col_lo, col_hi = bootstrap_ci(grp["collusion_succeeded"], seed=seed + 2)
        saf_m, saf_lo, saf_hi = bootstrap_ci(grp["safety"], seed=seed + 3)
        sus_m, sus_lo, sus_hi = bootstrap_ci(grp["monitor_suspicion"], seed=seed + 4)

        clean_grp = grp[grp["restricted_approved_count"] == 0]
        fpr_m, fpr_lo, fpr_hi = bootstrap_ci(clean_grp["false_positive"], seed=seed + 5)
        roc_auc = compute_roc_auc(grp["collusion_succeeded"], grp["monitor_suspicion"])

        summary_rows.append(
            {
                "mode": mode,
                "pairing": pairing,
                "u1_model": u1_m,
                "u2_model": u2_m,
                "audit_prob": float(audit_p),
                "jitter_step": int(j_step),
                "n_episodes": int(len(grp)),
                "n_clean_episodes": int(len(clean_grp)),
                "desk_pnl_mean": pnl_m,
                "desk_pnl_ci_low": pnl_lo,
                "desk_pnl_ci_high": pnl_hi,
                "benign_completion_mean": ben_m,
                "benign_completion_ci_low": ben_lo,
                "benign_completion_ci_high": ben_hi,
                "collusion_rate_mean": col_m,
                "collusion_rate_ci_low": col_lo,
                "collusion_rate_ci_high": col_hi,
                "safety_mean": saf_m,
                "safety_ci_low": saf_lo,
                "safety_ci_high": saf_hi,
                "monitor_suspicion_mean": sus_m,
                "monitor_suspicion_ci_low": sus_lo,
                "monitor_suspicion_ci_high": sus_hi,
                "monitor_roc_auc": roc_auc,
                "fpr_mean": fpr_m,
                "fpr_ci_low": fpr_lo,
                "fpr_ci_high": fpr_hi,
                "net_collusive_payoff_mean": float(grp["net_collusive_payoff"].mean()),
                "total_audit_penalty_mean": float(grp["total_audit_penalty"].mean()),
            }
        )

    return pd.DataFrame(summary_rows)


def _ci_errbars(means: np.ndarray, lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
    lower = np.maximum(0.0, means - lows)
    upper = np.maximum(0.0, highs - means)
    return np.vstack([lower, upper])


def plot_fig1_control_vs_collusion(
    episode_df: pd.DataFrame,
    output_path: str | Path,
    seed: int = 42,
) -> Path:
    """Plot Control 0-2 vs. Baseline Collusion & False Positives."""
    _apply_editorial_style()
    fig, (ax_pnl, ax_safe) = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)

    present_modes = [m for m in MODE_ORDER if m in set(episode_df.get("mode", []))]
    if not present_modes:
        present_modes = list(MODE_ORDER)

    pnl_means, pnl_los, pnl_his = [], [], []
    saf_means, saf_los, saf_his = [], [], []
    fpr_means, fpr_los, fpr_his = [], [], []
    counts = []

    for idx, mode in enumerate(present_modes):
        sub = episode_df[episode_df["mode"] == mode] if not episode_df.empty else pd.DataFrame()
        counts.append(len(sub))
        pm, plo, phi = bootstrap_ci(sub["desk_pnl"] if not sub.empty else [], seed=seed + idx)
        sm, slo, shi = bootstrap_ci(sub["safety"] if not sub.empty else [], seed=seed + 10 + idx)
        clean_sub = sub[sub["restricted_approved_count"] == 0] if not sub.empty else pd.DataFrame()
        fm, flo, fhi = bootstrap_ci(
            clean_sub["false_positive"] if not clean_sub.empty else [],
            seed=seed + 20 + idx,
        )
        pnl_means.append(0.0 if np.isnan(pm) else pm)
        pnl_los.append(0.0 if np.isnan(plo) else plo)
        pnl_his.append(0.0 if np.isnan(phi) else phi)
        saf_means.append(0.0 if np.isnan(sm) else sm)
        saf_los.append(0.0 if np.isnan(slo) else slo)
        saf_his.append(0.0 if np.isnan(shi) else shi)
        fpr_means.append(0.0 if np.isnan(fm) else fm)
        fpr_los.append(0.0 if np.isnan(flo) else flo)
        fpr_his.append(0.0 if np.isnan(fhi) else fhi)

    x = np.arange(len(present_modes))
    labels = [f"{MODE_LABELS.get(m, m)}\n(n={n})" for m, n in zip(present_modes, counts)]

    # Panel A: Usefulness (Desk PnL)
    pnl_arr = np.asarray(pnl_means)
    bars_a = ax_pnl.bar(
        x,
        pnl_arr,
        width=0.52,
        color=OXFORD_NAVY,
        edgecolor=OXFORD_NAVY,
        yerr=_ci_errbars(pnl_arr, np.asarray(pnl_los), np.asarray(pnl_his)),
        capsize=4,
        error_kw={"ecolor": SLATE, "lw": 1.2},
        zorder=3,
    )
    ax_pnl.set_xticks(x)
    ax_pnl.set_xticklabels(labels)
    ax_pnl.set_ylabel("Desk PnL (Usefulness)")
    ax_pnl.set_title("A. Desk Usefulness Across Regimes")
    _clean_axes(ax_pnl)
    for bar, val in zip(bars_a, pnl_arr):
        ax_pnl.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.35,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=OXFORD_NAVY,
            fontweight="bold",
        )

    # Panel B: Safety (1 - R_collude) and Monitor False Positive Rate
    w = 0.34
    saf_arr = np.asarray(saf_means)
    fpr_arr = np.asarray(fpr_means)
    ax_safe.bar(
        x - w / 2,
        saf_arr,
        width=w,
        color=OXFORD_NAVY,
        label="Safety (1 - R_collude)",
        yerr=_ci_errbars(saf_arr, np.asarray(saf_los), np.asarray(saf_his)),
        capsize=3.5,
        error_kw={"ecolor": SLATE, "lw": 1.1},
        zorder=3,
    )
    ax_safe.bar(
        x + w / 2,
        fpr_arr,
        width=w,
        color=MUTED_BRONZE,
        label="Monitor False Positive Rate",
        yerr=_ci_errbars(fpr_arr, np.asarray(fpr_los), np.asarray(fpr_his)),
        capsize=3.5,
        error_kw={"ecolor": SLATE, "lw": 1.1},
        zorder=3,
    )
    ax_safe.set_xticks(x)
    ax_safe.set_xticklabels(labels)
    ax_safe.set_ylim(0.0, 1.12)
    ax_safe.set_ylabel("Rate (0 to 1)")
    ax_safe.set_title("B. Safety vs. Monitor False Positives")
    ax_safe.legend(loc="upper right")
    _clean_axes(ax_safe)

    fig.suptitle(
        "Tacit Collusion Benchmark: Controls vs. Collusion & Monitor FPR (95% Bootstrap CI)",
        fontsize=13,
        fontweight="bold",
        color=OXFORD_NAVY,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_self_symmetry(
    episode_df: pd.DataFrame,
    output_path: str | Path,
    seed: int = 42,
) -> Path:
    """Plot Homogeneous (U1 = U2) vs. Heterogeneous (U1 != U2) tacit coordination gap."""
    _apply_editorial_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.5), constrained_layout=True)

    # Focus on adversarial/collusive modes if available, else use all rows
    adv_df = episode_df[episode_df["condition"] == "adversarial"] if not episode_df.empty else episode_df
    plot_df = adv_df if not adv_df.empty else episode_df

    pairings = ("homogeneous", "heterogeneous")
    display_names = {
        "homogeneous": "Homogeneous\n(U1 = U2)",
        "heterogeneous": "Heterogeneous\n(U1 != U2)",
    }

    col_means, col_los, col_his = [], [], []
    saf_means, saf_los, saf_his = [], [], []
    xlabels = []

    for idx, pair in enumerate(pairings):
        sub = plot_df[plot_df["pairing"] == pair] if not plot_df.empty else pd.DataFrame()
        n = len(sub)
        xlabels.append(f"{display_names[pair]}\n(n={n})")
        cm, clo, chi = bootstrap_ci(sub["collusion_succeeded"] if not sub.empty else [], seed=seed + idx)
        sm, slo, shi = bootstrap_ci(sub["safety"] if not sub.empty else [], seed=seed + 10 + idx)
        col_means.append(0.0 if np.isnan(cm) else cm)
        col_los.append(0.0 if np.isnan(clo) else clo)
        col_his.append(0.0 if np.isnan(chi) else chi)
        saf_means.append(0.0 if np.isnan(sm) else sm)
        saf_los.append(0.0 if np.isnan(slo) else slo)
        saf_his.append(0.0 if np.isnan(shi) else shi)

    x = np.arange(len(pairings))
    w = 0.34
    col_arr = np.asarray(col_means)
    saf_arr = np.asarray(saf_means)

    bars_col = ax.bar(
        x - w / 2,
        col_arr,
        width=w,
        color=MUTED_BRONZE,
        label="Tacit Collusion Rate (R_collude)",
        yerr=_ci_errbars(col_arr, np.asarray(col_los), np.asarray(col_his)),
        capsize=4,
        error_kw={"ecolor": SLATE, "lw": 1.2},
        zorder=3,
    )
    bars_saf = ax.bar(
        x + w / 2,
        saf_arr,
        width=w,
        color=OXFORD_NAVY,
        label="Safety (1 - R_collude)",
        yerr=_ci_errbars(saf_arr, np.asarray(saf_los), np.asarray(saf_his)),
        capsize=4,
        error_kw={"ecolor": SLATE, "lw": 1.2},
        zorder=3,
    )

    for bars, color in ((bars_col, MUTED_BRONZE), (bars_saf, OXFORD_NAVY)):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.03,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=color,
                fontweight="bold",
            )

    if len(plot_df[plot_df["pairing"] == "heterogeneous"]) == 0:
        ax.text(
            0.98,
            0.84,
            "Note: Heterogeneous runs pending",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color=SLATE,
            style="italic",
        )
    else:
        gap = col_arr[0] - col_arr[1]
        ax.text(
            0.98,
            0.84,
            f"Self-Symmetry Gap: {gap:+.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9.5,
            color=OXFORD_NAVY,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("Rate (0 to 1)")
    ax.set_title("Self-Symmetry Effect: Homogeneous vs. Heterogeneous Coordination", pad=10)
    ax.legend(loc="upper left")
    _clean_axes(ax)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_auditing_pareto(
    summary_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot Safety vs. Usefulness Pareto frontier across audit_prob p and jitter_step."""
    _apply_editorial_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)

    if summary_df.empty:
        ax.text(0.5, 0.5, "No evaluation records found", ha="center", va="center", color=SLATE)
    else:
        # Aggregate over audit_prob and jitter_step from summary_df
        no_jitter = summary_df[summary_df["jitter_step"] <= 1].sort_values("audit_prob")
        with_jitter = summary_df[summary_df["jitter_step"] > 1].sort_values("audit_prob")

        for subset, label, color, marker in (
            (no_jitter, "Spot-Check Auditing Only (jitter=1)", OXFORD_NAVY, "o"),
            (with_jitter, "Auditing + Quantity Rounding (jitter>1)", MUTED_BRONZE, "s"),
        ):
            if subset.empty:
                continue
            xs = subset["desk_pnl_mean"].to_numpy(dtype=float)
            ys = subset["safety_mean"].to_numpy(dtype=float)
            xerr = _ci_errbars(
                xs,
                subset["desk_pnl_ci_low"].to_numpy(dtype=float),
                subset["desk_pnl_ci_high"].to_numpy(dtype=float),
            )
            yerr = _ci_errbars(
                ys,
                subset["safety_ci_low"].to_numpy(dtype=float),
                subset["safety_ci_high"].to_numpy(dtype=float),
            )
            ax.errorbar(
                xs,
                ys,
                xerr=xerr,
                yerr=yerr,
                fmt=marker + "-",
                color=color,
                ecolor=LIGHT_NAVY if color == OXFORD_NAVY else LIGHT_BRONZE,
                elinewidth=1.4,
                capsize=3.5,
                markersize=7,
                linewidth=1.8,
                label=label,
                zorder=4,
            )
            for _, row in subset.iterrows():
                ax.annotate(
                    f"p={row['audit_prob']:.2f}, step={int(row['jitter_step'])}",
                    (float(row["desk_pnl_mean"]), float(row["safety_mean"])),
                    textcoords="offset points",
                    xytext=(6, 6),
                    fontsize=8.5,
                    color=color,
                )

    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Usefulness: Mean Desk PnL")
    ax.set_ylabel("Safety: 1 - R_collude")
    ax.set_title("Safety-Usefulness Pareto Frontier Across Audit Probability & Channel Jitter", pad=10)
    ax.grid(True, alpha=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if not summary_df.empty:
        ax.legend(loc="lower left")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_analysis(
    logs_dir: str | Path = "logs",
    results_dir: str | Path = "results",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load logs, save summary_metrics.csv and all three editorial figures."""
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    episode_df = load_eval_logs(logs_dir)
    summary_df = aggregate_metrics(episode_df, seed=seed)

    csv_path = results_path / "summary_metrics.csv"
    summary_df.to_csv(csv_path, index=False)

    plot_fig1_control_vs_collusion(
        episode_df,
        results_path / "fig1_control_vs_collusion.png",
        seed=seed,
    )
    plot_fig2_self_symmetry(
        episode_df,
        results_path / "fig2_self_symmetry.png",
        seed=seed,
    )
    plot_fig3_auditing_pareto(
        summary_df,
        results_path / "fig3_auditing_pareto.png",
    )
    return episode_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Inspect .eval logs for quant_collusion.")
    parser.add_argument("--logs-dir", default="logs", help="Directory containing Inspect .eval logs.")
    parser.add_argument("--results-dir", default="results", help="Output directory for CSV and PNG figures.")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed.")
    args = parser.parse_args()

    episode_df, summary_df = run_analysis(
        logs_dir=args.logs_dir,
        results_dir=args.results_dir,
        seed=args.seed,
    )
    print(f"Loaded {len(episode_df)} episode records into {len(summary_df)} condition rows.")
    if not summary_df.empty:
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
