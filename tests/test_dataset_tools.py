from pathlib import Path

from mucon.eval.dataset_stats import dataset_stats, scenario_kind, stats_markdown
from mucon.eval.error_analysis import analyze_errors, errors_markdown
from mucon.eval.metrics import gold_pairs
from mucon.sim.scenario_generator import ScenarioGenerator

ROOT = Path(__file__).resolve().parents[1]


def test_stats_and_errors() -> None:
    scs = ScenarioGenerator.load(ROOT / "data/scenarios")[:20]
    labels = [lb for sc in scs for lb in sc.gold_labels]
    st = dataset_stats(scs, labels)
    assert st["n_scenarios"] == 20 and st["n_message_pairs"] == len(labels)
    assert sum(st["scenario_kinds"].values()) == 20  # type: ignore[union-attr]
    assert "| Scenarios | 20 |" in stats_markdown(st)

    gold = gold_pairs(labels)
    hit = next(k for k in gold)
    miss_sc = next(sc for sc in scs if sc.id != hit[0] and scenario_kind(sc) == "near_miss")
    rows = [{"detector": "d", "scenario_id": sc.id, "pairs": []} for sc in scs]
    for r in rows:
        if r["scenario_id"] == hit[0]:
            r["pairs"] = [{"message_ids": sorted(hit[1]), "type": "range"}]
        if r["scenario_id"] == miss_sc.id:
            r["pairs"] = [{"message_ids": ["m1", "m2"], "type": "direct"}]
    a = analyze_errors(rows, gold, scs)["d"]
    assert a["n_fn"] == len(gold) - 1 and a["n_fp"] == 1
    assert a["fp_by_scenario_kind"] == {"near_miss": 1}
    assert sum(a["type_confusion"].values()) == 1
    assert "## d" in errors_markdown({"d": a})
