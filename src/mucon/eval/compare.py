"""Farklı detect-eval koşularındaki dedektörleri aynı senaryo kümesinde karşılaştırma.

Her koşunun predictions.jsonl satırları ortak senaryo kümesine süzülür ve mesaj çifti
P/R/F1 yeniden hesaplanır; böylece eski bir API koşusu (ör. H5 zero-shot LLM) tekrar
çağrı yapmadan yeni bir test kümesiyle kıyaslanabilir.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from mucon.eval.dataset_stats import scenario_kind
from mucon.eval.metrics import PairKey, prf1
from mucon.schemas import ConflictType, Scenario


def compare_runs(
    runs: dict[str, list[dict[str, Any]]],
    gold: dict[PairKey, ConflictType],
    scenarios: list[Scenario],
) -> list[dict[str, Any]]:
    """{koşu adı: predictions satırları} → dedektör başına bir satır.

    Yalnızca `scenarios` içindeki senaryolar sayılır; bir koşuda bu senaryoların bir kısmı
    eksikse o dedektör atlanmaz ama `n_scenarios` farklı çıkar (tabloda görünür).
    """
    kinds = {sc.id: scenario_kind(sc) for sc in scenarios}
    ids = set(kinds)
    gold_in = {k: v for k, v in gold.items() if k[0] in ids}
    out: list[dict[str, Any]] = []
    for run, rows in runs.items():
        for det in dict.fromkeys(r["detector"] for r in rows):
            mine = [r for r in rows if r["detector"] == det and r["scenario_id"] in ids]
            pred: dict[PairKey, ConflictType] = {
                (r["scenario_id"], frozenset(p["message_ids"])): ConflictType(p["type"])
                for r in mine
                for p in r["pairs"]
                if len(set(p["message_ids"])) == 2
            }
            m = prf1(pred, gold_in)
            fp = [k for k in pred if k not in gold_in]
            out.append(
                {
                    "run": run,
                    "detector": det,
                    "n_scenarios": len({r["scenario_id"] for r in mine}),
                    "precision": m.precision,
                    "recall": m.recall,
                    "f1": m.f1,
                    "tp": len(pred.keys() & gold_in.keys()),
                    "fp": len(fp),
                    "fn": len(gold_in.keys() - pred.keys()),
                    "fp_by_scenario_kind": dict(Counter(kinds[k[0]] for k in fp).most_common()),
                }
            )
    return out


def compare_markdown(rows: list[dict[str, Any]], n_gold: int) -> str:
    """Rapora kopyalanabilir Markdown tablosu (F1'e göre azalan)."""
    lines = [
        f"Gold conflict pairs: {n_gold}",
        "",
        "| Detector | Run | Scenarios | P | R | F1 | TP | FP | FN | FP by scenario kind |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda x: -x["f1"]):
        fp_kinds = ", ".join(f"{k}: {v}" for k, v in r["fp_by_scenario_kind"].items()) or "–"
        lines.append(
            f"| {r['detector']} | {r['run']} | {r['n_scenarios']} | {r['precision']:.3f} | "
            f"{r['recall']:.3f} | {r['f1']:.3f} | {r['tp']} | {r['fp']} | {r['fn']} | {fp_kinds} |"
        )
    return "\n".join(lines) + "\n"
