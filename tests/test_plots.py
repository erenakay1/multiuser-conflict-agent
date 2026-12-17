from pathlib import Path

import pandas as pd
import pytest

from mucon.eval import plots


def _frame() -> pd.DataFrame:
    rows = []
    for k in range(24):
        for j, strat in enumerate(["s0_naive", "s2_hierarchy", "s4_borda"]):
            sat = 0.5 + 0.1 * j + 0.01 * (k % 5)
            rows.append(
                {
                    "scenario_id": f"sc{k}",
                    "strategy": strat,
                    "detector": "oracle",
                    "kind": ["direct", "range", "none"][k % 3],
                    "n_users": 2 + k % 3,
                    "task_success": float(k % 4 != 0),
                    "mean_satisfaction": sat,
                    "min_satisfaction": sat - 0.2,
                    "satisfaction_gap": 0.2,
                    "graded_mean_satisfaction": sat + 0.05,
                    "graded_min_satisfaction": sat - 0.1,
                    "n_interruptions": j,
                    "n_turns": 5 + j,
                }
            )
    return pd.DataFrame(rows)


def test_experiment_figures(tmp_path: Path) -> None:
    paths = plots.experiment_figures(_frame(), tmp_path / "figures")
    names = {p.name for p in paths}
    assert {"fig_outcomes.png", "fig_efficiency.png", "fig_graded.png"} <= names
    assert "fig_min_satisfaction_by_kind.png" in names
    assert all(p.exists() and p.stat().st_size > 5_000 for p in paths)


def test_figures_per_detector_and_without_graded(tmp_path: Path) -> None:
    df = _frame()
    df["graded_mean_satisfaction"] = float("nan")
    df["graded_min_satisfaction"] = float("nan")
    other = df.copy()
    other["detector"] = "deberta"
    names = {p.name for p in plots.experiment_figures(pd.concat([df, other]), tmp_path)}
    assert "fig_outcomes_oracle.png" in names and "fig_outcomes_deberta.png" in names
    assert not any("graded" in n for n in names)


def test_grouped_bars(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {"Precision": [1.0, 0.89], "Recall": [1.0, 1.0], "F1": [1.0, 0.94]},
        index=["Rule-based", "DeBERTa"],
    )
    out = plots.grouped_bars(table, ["Precision", "Recall", "F1"], tmp_path / "f.png")
    assert out.exists()
    with pytest.raises(ValueError):
        plots.grouped_bars(
            table.assign(X=1.0), ["Precision", "Recall", "F1", "X"], tmp_path / "g.png"
        )
