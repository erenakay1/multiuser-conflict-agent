"""Rapor grafikleri (statik PNG, 300 dpi; Times New Roman, İngilizce etiketler).

Kimlik (strateji / dedektör) her zaman eksen etiketindedir; renk yalnızca yardımcıdır, bu
yüzden grafikler gri tonlu baskıda da okunur. Hata çubukları ortalamanın %95 güven aralığıdır
(normal yaklaşım: 1,96 × standart hata).
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

STRATEGY_LABELS: dict[str, str] = {
    "s0_naive": "S0\nNaive",
    "s1_last_wins": "S1\nLast wins",
    "s2_hierarchy": "S2\nHierarchy\n(ask)",
    "s3_compromise": "S3\nCompromise",
    "s4_majority": "S4\nMajority",
    "s4_borda": "S4\nBorda",
    "s4_group_vote": "S4\nVote",
}
METRIC_LABELS: dict[str, str] = {
    "task_success": "Task success rate",
    "mean_satisfaction": "Mean user satisfaction",
    "min_satisfaction": "Minimum user satisfaction",
    "satisfaction_gap": "Satisfaction gap (max − min)",
    "graded_mean_satisfaction": "Mean satisfaction (graded)",
    "graded_min_satisfaction": "Minimum satisfaction (graded)",
    "n_interruptions": "Interruptions per session",
    "n_turns": "Messages per session",
}
KIND_LABELS: dict[str, str] = {
    "direct": "Direct",
    "range": "Range",
    "indirect": "Indirect",
    "revision": "Revision",
    "near_miss": "Near miss\n(no conflict)",
    "none": "No conflict",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
        }
    )


def _ci95(values: pd.Series) -> float:
    v = values.dropna()
    return 1.96 * float(v.std(ddof=1)) / math.sqrt(len(v)) if len(v) > 1 else 0.0


STRATEGY_NAMES: dict[str, str] = {
    "s0_naive": "S0 Naive",
    "s1_last_wins": "S1 Last wins",
    "s2_hierarchy": "S2 Hierarchy (ask)",
    "s3_compromise": "S3 Compromise",
    "s4_majority": "S4 Majority vote",
    "s4_borda": "S4 Borda count",
    "s4_group_vote": "S4 Group vote",
}

PAGE_WIDTH_IN = 6.3  # A4, 2,5 cm kenar boşlukları


def strategy_bars(
    df: pd.DataFrame,
    metrics: list[str],
    path: Path,
    *,
    unit_interval: bool = True,
    color: str = BLUE,
) -> Path:
    """Metrik başına bir panel: strateji ortalamaları (yatay çubuk) ve %95 güven aralığı.

    Strateji adları yalnızca sol panelde yazılır; paneller aynı satır sırasını paylaşır.
    """
    _style()
    strategies = list(dict.fromkeys(df["strategy"]))
    names = [STRATEGY_NAMES.get(s, s) for s in strategies]
    y = list(range(len(strategies)))
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(PAGE_WIDTH_IN, 0.34 * len(strategies) + 0.9),
        sharey=True,
        squeeze=False,
    )
    for ax, metric in zip(axes[0], metrics, strict=True):
        groups = [df.loc[df["strategy"] == s, metric] for s in strategies]
        means = [float(g.mean()) for g in groups]
        errs = [_ci95(g) for g in groups]
        ax.barh(
            y,
            means,
            height=0.62,
            color=color,
            xerr=errs,
            ecolor=INK,
            capsize=2,
            error_kw={"elinewidth": 0.8, "capthick": 0.8},
            zorder=2,
        )
        limit = 1.0 if unit_interval else max(m + e for m, e in zip(means, errs, strict=True))
        for k, (m, e) in enumerate(zip(means, errs, strict=True)):
            ax.text(m + e + limit * 0.03, k, f"{m:.2f}", va="center", ha="left", fontsize=8.5)
        ax.set_xlim(0, limit * 1.22)
        if unit_interval:
            ax.set_xticks([0, 0.5, 1.0])
        ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, colors=INK)
        ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=9.5)
    axes[0][0].set_yticks(y, names)
    axes[0][0].invert_yaxis()
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path)
    plt.close(fig)
    return path


def heatmap(
    df: pd.DataFrame,
    by: str,
    metric: str,
    path: Path,
    *,
    row_labels: dict[str, str] | None = None,
    row_order: list[str] | None = None,
    row_title: str = "",
) -> Path:
    """Satır = `by` (ör. senaryo türü), sütun = strateji, hücre = metrik ortalaması (yazılı)."""
    _style()
    strategies = list(dict.fromkeys(df["strategy"]))
    table = df.pivot_table(index=by, columns="strategy", values=metric, aggfunc="mean")
    rows = [r for r in (row_order or list(table.index)) if r in table.index]
    table = table.loc[rows, strategies]
    counts = df[df["strategy"] == strategies[0]].groupby(by).size()
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH_IN, 0.36 * len(rows) + 1.2))
    lo = min(0.5, float(table.min().min()))
    im = ax.imshow(
        table.to_numpy(dtype=float),
        cmap="Blues",
        vmin=lo - 0.15,
        vmax=1.9 * max(1.0, float(table.max().max())),
        aspect="auto",
    )
    ax.set_xticks(range(len(strategies)), [STRATEGY_LABELS.get(s, s) for s in strategies])
    ax.set_yticks(
        range(len(rows)),
        [f"{(row_labels or {}).get(str(r), str(r))}  (n={int(counts.get(r, 0))})" for r in rows],
    )
    ax.tick_params(length=0)
    ax.tick_params(axis="y", colors=INK)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(rows)):
        for j in range(len(strategies)):
            ax.text(j, i, f"{table.iat[i, j]:.2f}", ha="center", va="center", fontsize=9, color=INK)
    ax.set_xticks([k - 0.5 for k in range(1, len(strategies))], minor=True)
    ax.set_yticks([k - 0.5 for k in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    if row_title:
        ax.set_ylabel(row_title)
    ax.set_xlabel(METRIC_LABELS.get(metric, metric), labelpad=8)
    del im
    fig.savefig(path)
    plt.close(fig)
    return path


def grouped_bars(
    table: pd.DataFrame, series: list[str], path: Path, *, ylabel: str = "", fmt: str = ".2f"
) -> Path:
    """Satır = kategori (indeks), `series` = yan yana çubuklar (en fazla 3; ör. P / R / F1)."""
    if len(series) > 3:
        raise ValueError("en fazla 3 seri")
    _style()
    colors = [BLUE, ORANGE, AQUA]
    hatches = ["", "///", "..."]
    n, width = len(table), 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(4.5, 1.35 * n + 1.2), 3.2))
    for k, name in enumerate(series):
        xs = [i - 0.4 + width * (k + 0.5) for i in range(n)]
        vals = [float(v) for v in table[name]]
        ax.bar(
            xs,
            vals,
            width=width * 0.9,
            color=colors[k],
            hatch=hatches[k],
            edgecolor="white",
            linewidth=0.6,
            label=name,
            zorder=2,
        )
        for x, v in zip(xs, vals, strict=True):
            ax.text(x, v + 0.015, format(v, fmt), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(n), [str(i) for i in table.index])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.legend(
        frameon=False, ncols=len(series), loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=9
    )
    fig.savefig(path)
    plt.close(fig)
    return path


def experiment_figures(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Strateji deneyinin standart grafikleri (`mucon analyze`); dedektör başına ayrı dosyalar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    kinds = ["direct", "range", "indirect", "revision", "near_miss", "none"]
    for det in dict.fromkeys(df["detector"]):
        sub = df[df["detector"] == det]
        tag = f"_{det}" if df["detector"].nunique() > 1 else ""
        paths.append(
            strategy_bars(
                sub,
                ["task_success", "mean_satisfaction", "min_satisfaction"],
                out_dir / f"fig_outcomes{tag}.png",
            )
        )
        paths.append(
            strategy_bars(
                sub,
                ["n_interruptions", "n_turns"],
                out_dir / f"fig_efficiency{tag}.png",
                unit_interval=False,
                color=ORANGE,
            )
        )
        if not sub["graded_min_satisfaction"].isna().all():
            paths.append(
                strategy_bars(
                    sub,
                    ["graded_mean_satisfaction", "graded_min_satisfaction", "satisfaction_gap"],
                    out_dir / f"fig_graded{tag}.png",
                )
            )
        if sub["kind"].nunique() > 1:
            for metric in ("min_satisfaction", "task_success"):
                paths.append(
                    heatmap(
                        sub,
                        "kind",
                        metric,
                        out_dir / f"fig_{metric}_by_kind{tag}.png",
                        row_labels=KIND_LABELS,
                        row_order=kinds,
                        row_title="Scenario kind",
                    )
                )
            paths.append(
                heatmap(
                    sub[sub["kind"].isin(["direct", "range", "indirect"])],
                    "n_users",
                    "min_satisfaction",
                    out_dir / f"fig_min_satisfaction_by_group_size{tag}.png",
                    row_labels={"2": "2 users", "3": "3 users", "4": "4 users"},
                    row_title="Group size (cross-user conflicts)",
                )
            )
    return paths
