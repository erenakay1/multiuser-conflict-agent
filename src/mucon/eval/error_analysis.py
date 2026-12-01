"""Dedektör hata analizi: kaçırılan (FN) ve yanlış alarm (FP) çiftleri, tür karışıklığı.

Girdi `detect-eval` çıktısıdır (predictions.jsonl). Her hata, iki mesajın metni, altın
kısıtların öznitelikleri ve senaryo türüyle birlikte listelenir; özetler kategoriye göre sayılır.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from mucon.eval.dataset_stats import scenario_kind
from mucon.eval.metrics import PairKey
from mucon.schemas import ConflictType, Scenario


def _pair_info(sc: Scenario, msgs: list[str]) -> dict[str, Any]:
    text = {m.id: m.text for m in sc.scripted_messages}
    attr = {c.source_message_id: c.type.value for c in sc.gold_constraints}
    return {
        "scenario_id": sc.id,
        "kind": scenario_kind(sc),
        "message_ids": msgs,
        "texts": [text.get(m, "?") for m in msgs],
        "attributes": "+".join(sorted(attr.get(m, "?") for m in msgs)),
    }


def analyze_errors(
    rows: list[dict[str, Any]], gold: dict[PairKey, ConflictType], scenarios: list[Scenario]
) -> dict[str, dict[str, Any]]:
    """Dedektör başına FN/FP listeleri, kategorik sayımlar ve tür karışıklık matrisi."""
    by_id = {sc.id: sc for sc in scenarios}
    out: dict[str, dict[str, Any]] = {}
    for det in dict.fromkeys(r["detector"] for r in rows):
        pred: dict[PairKey, str] = {}
        for r in rows:
            if r["detector"] == det:
                for p in r["pairs"]:
                    pred[(r["scenario_id"], frozenset(p["message_ids"]))] = p["type"]
        ids = {r["scenario_id"] for r in rows if r["detector"] == det}
        g = {k: t for k, t in gold.items() if k[0] in ids}
        fn = [
            {**_pair_info(by_id[k[0]], sorted(k[1])), "gold_type": t.value}
            for k, t in sorted(g.items(), key=lambda kv: (kv[0][0], sorted(kv[0][1])))
            if k not in pred
        ]
        fp = [
            {**_pair_info(by_id[k[0]], sorted(k[1])), "predicted_type": t}
            for k, t in sorted(pred.items(), key=lambda kv: (kv[0][0], sorted(kv[0][1])))
            if k not in g
        ]
        confusion = Counter(f"{g[k].value}->{pred[k]}" for k in g.keys() & pred.keys())
        out[det] = {
            "n_fn": len(fn),
            "n_fp": len(fp),
            "fn_by_gold_type": dict(Counter(e["gold_type"] for e in fn).most_common()),
            "fp_by_scenario_kind": dict(Counter(e["kind"] for e in fp).most_common()),
            "fp_by_attributes": dict(Counter(e["attributes"] for e in fp).most_common(10)),
            "fp_by_predicted_type": dict(Counter(e["predicted_type"] for e in fp).most_common()),
            "type_confusion": dict(confusion.most_common()),
            "false_negatives": fn,
            "false_positives": fp,
        }
    return out


def errors_markdown(analysis: dict[str, dict[str, Any]], *, examples: int = 8) -> str:
    """Hata özetinin Markdown hali (rapora/incelemeye)."""
    lines: list[str] = []
    for det, a in analysis.items():
        lines += [
            f"## {det}",
            "",
            f"- False negatives: {a['n_fn']} — by gold type: {a['fn_by_gold_type']}",
            f"- False positives: {a['n_fp']} — by scenario kind: {a['fp_by_scenario_kind']}",
            f"- FP by attributes: {a['fp_by_attributes']}",
            f"- FP by predicted type: {a['fp_by_predicted_type']}",
            f"- Type confusion on found pairs (gold->pred): {a['type_confusion']}",
            "",
        ]
        for title, key, tkey in (
            ("Missed conflicts (examples)", "false_negatives", "gold_type"),
            ("False alarms (examples)", "false_positives", "predicted_type"),
        ):
            if a[key]:
                lines += [f"### {title}", ""]
                for e in a[key][:examples]:
                    t1, t2 = e["texts"]
                    lines.append(f"- {e['scenario_id']} ({e['kind']}, {e[tkey]}): “{t1}” × “{t2}”")
                lines.append("")
    return "\n".join(lines)
