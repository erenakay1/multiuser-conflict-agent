"""İstatistiksel karşılaştırma: eşleştirilmiş Wilcoxon işaretli sıra testi."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Literal

import pandas as pd
from pydantic import BaseModel


class WilcoxonResult(BaseModel):
    statistic: float
    p_value: float
    n: int
    effect_size: float | None = None  # r = Z / sqrt(n)


def wilcoxon_compare(
    a: Sequence[float],
    b: Sequence[float],
    *,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> WilcoxonResult:
    """Aynı senaryolar üzerindeki iki stratejinin eşleştirilmiş skorlarını karşılaştırır.

    Farkı sıfır olan çiftler atılır (Wilcoxon'un klasik yöntemi); `n` kalan çift sayısıdır.
    Hiç fark yoksa test tanımsızdır: p = 1.0 ve etki büyüklüğü None döner.
    Etki büyüklüğü r = |Z| / sqrt(n); Z, p değerinden normal yaklaşımla hesaplanır.
    """
    from scipy.stats import norm, wilcoxon

    if len(a) != len(b):
        raise ValueError("eşleştirilmiş örnekler aynı uzunlukta olmalı")
    diffs = [x - y for x, y in zip(a, b, strict=True) if x != y]
    n = len(diffs)
    if n == 0:
        return WilcoxonResult(statistic=0.0, p_value=1.0, n=0)
    res = wilcoxon(diffs, alternative=alternative)
    p = float(res.pvalue)
    tail = p / 2 if alternative == "two-sided" else p
    z = abs(float(norm.isf(min(max(tail, 1e-300), 0.5))))
    return WilcoxonResult(
        statistic=float(res.statistic), p_value=p, n=n, effect_size=min(z / math.sqrt(n), 1.0)
    )


def adjust_p_values(
    p_values: Sequence[float], correction: Literal["holm", "bonferroni", "none"] = "holm"
) -> list[float]:
    """Çoklu karşılaştırma düzeltmesi; sonuçlar girdiyle aynı sıradadır."""
    m = len(p_values)
    if correction == "none":
        return list(p_values)
    if correction == "bonferroni":
        return [min(1.0, p * m) for p in p_values]
    if correction != "holm":
        raise ValueError(f"bilinmeyen düzeltme: {correction}")
    out = [0.0] * m
    running = 0.0
    for rank, k in enumerate(sorted(range(m), key=lambda k: p_values[k])):
        running = max(running, min(1.0, (m - rank) * p_values[k]))
        out[k] = running
    return out


def pairwise_wilcoxon(
    df: pd.DataFrame,
    metric: str,
    *,
    by: str = "strategy",
    pair_on: str = "scenario_id",
    correction: Literal["holm", "bonferroni", "none"] = "holm",
) -> pd.DataFrame:
    """Tüm strateji çiftleri için Wilcoxon + çoklu karşılaştırma düzeltmesi.

    `df` uzun biçimdedir (satır = koşu). Yalnızca iki stratejide de bulunan senaryolar eşleştirilir.
    Sütunlar: a, b, n_pairs, mean_a, mean_b, n, statistic, p_value, p_adjusted, effect_size.
    """
    wide = df.pivot_table(index=pair_on, columns=by, values=metric, aggfunc="mean")
    rows: list[dict[str, object]] = []
    for a, b in itertools.combinations(list(wide.columns), 2):
        both = wide[[a, b]].dropna()
        res = wilcoxon_compare(both[a].tolist(), both[b].tolist())
        rows.append(
            {
                "a": a,
                "b": b,
                "n_pairs": len(both),
                "mean_a": float(both[a].mean()) if len(both) else float("nan"),
                "mean_b": float(both[b].mean()) if len(both) else float("nan"),
                **res.model_dump(),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out.insert(
            out.columns.get_loc("p_value") + 1,
            "p_adjusted",
            adjust_p_values(out["p_value"].tolist(), correction),
        )
    return out
