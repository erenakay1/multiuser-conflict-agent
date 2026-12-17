import pandas as pd
import pytest

from mucon.eval.stats import adjust_p_values, pairwise_wilcoxon, wilcoxon_compare


def test_wilcoxon_detects_consistent_difference() -> None:
    a = [0.9, 0.8, 1.0, 0.7, 0.95, 0.85, 0.9, 0.75, 0.8, 1.0]
    b = [x - 0.1 * (k + 1) / 10 for k, x in enumerate(a)]
    res = wilcoxon_compare(a, b)
    assert res.n == 10 and res.p_value < 0.01
    assert res.effect_size is not None and 0.5 < res.effect_size <= 1.0
    assert wilcoxon_compare(a, b, alternative="less").p_value > 0.9


def test_wilcoxon_identical_samples() -> None:
    res = wilcoxon_compare([1.0, 0.5, 0.0], [1.0, 0.5, 0.0])
    assert res.n == 0 and res.p_value == 1.0 and res.effect_size is None


def test_wilcoxon_length_mismatch() -> None:
    with pytest.raises(ValueError):
        wilcoxon_compare([1.0], [1.0, 2.0])


def test_adjust_p_values() -> None:
    p = [0.01, 0.04, 0.03]
    assert adjust_p_values(p, "none") == p
    assert adjust_p_values(p, "bonferroni") == pytest.approx([0.03, 0.12, 0.09])
    assert adjust_p_values(p, "holm") == pytest.approx([0.03, 0.06, 0.06])
    assert adjust_p_values([0.5, 0.9], "holm") == pytest.approx([1.0, 1.0])


def test_pairwise_wilcoxon_pairs_on_scenario() -> None:
    rows = []
    for k in range(12):
        rows.append({"scenario_id": f"sc{k}", "strategy": "s0", "score": 0.5 + 0.01 * k})
        rows.append({"scenario_id": f"sc{k}", "strategy": "s1", "score": 0.5 + 0.01 * k})
        if k < 10:  # s2 iki senaryoda eksik → yalnızca ortak senaryolar eşleşir
            rows.append({"scenario_id": f"sc{k}", "strategy": "s2", "score": 0.9 + 0.005 * k})
    out = pairwise_wilcoxon(pd.DataFrame(rows), "score")
    assert len(out) == 3 and list(out.columns[:3]) == ["a", "b", "n_pairs"]
    same = out[(out.a == "s0") & (out.b == "s1")].iloc[0]
    assert same.n_pairs == 12 and same.p_value == 1.0 and same.p_adjusted == 1.0
    diff = out[(out.a == "s0") & (out.b == "s2")].iloc[0]
    assert diff.n_pairs == 10 and diff.p_adjusted < 0.05 and diff.mean_b > diff.mean_a
