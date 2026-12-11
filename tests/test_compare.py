"""detect-compare: koşuları ortak senaryo kümesine süzüp P/R/F1 hesaplama."""

from pathlib import Path

from mucon.eval.compare import compare_markdown, compare_runs
from mucon.eval.metrics import gold_pairs
from mucon.sim.scenario_generator import ScenarioGenerator

ROOT = Path(__file__).resolve().parents[1]


def test_compare_runs_filters_to_scenarios() -> None:
    scs = ScenarioGenerator.load(ROOT / "data/scenarios")[:30]
    gold = gold_pairs([lb for sc in scs for lb in sc.gold_labels])
    sid, pair = next(iter(gold))
    near = next(sc for sc in scs if sc.description.endswith("near_miss"))
    perfect = [
        {
            "detector": "d",
            "scenario_id": sc.id,
            "pairs": [
                {"message_ids": sorted(k[1]), "type": t.value}
                for k, t in gold.items()
                if k[0] == sc.id
            ],
        }
        for sc in scs
    ]
    noisy = [
        {
            "detector": "n",
            "scenario_id": sid,
            "pairs": [{"message_ids": sorted(pair), "type": "direct"}],
        },
        {
            "detector": "n",
            "scenario_id": near.id,
            "pairs": [{"message_ids": ["m1", "m2"], "type": "direct"}],
        },
        {
            "detector": "n",
            "scenario_id": "outside",
            "pairs": [{"message_ids": ["m1", "m2"], "type": "direct"}],
        },
    ]
    rows = {r["detector"]: r for r in compare_runs({"a": perfect, "b": noisy}, gold, scs)}
    assert rows["d"]["f1"] == 1.0 and rows["d"]["n_scenarios"] == 30
    n = rows["n"]
    assert (n["tp"], n["fp"], n["fn"]) == (1, 1, len(gold) - 1)  # "outside" sayılmaz
    assert n["fp_by_scenario_kind"] == {"near_miss": 1}
    md = compare_markdown(list(rows.values()), len(gold))
    assert md.index("| d |") < md.index("| n |")
