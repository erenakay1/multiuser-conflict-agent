"""H6 DeBERTa veri hazırlığı: senaryo bazlı bölme ve mesaj çifti satırları (model indirmez)."""

from collections import Counter
from pathlib import Path

import pytest

from mucon.config import load_deberta_config
from mucon.detect.deberta import build_pair_dataset, pair_rows, split_scenarios
from mucon.eval.dataset_stats import scenario_kind
from mucon.sim.scenario_generator import ScenarioGenerator

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/h6_deberta.yaml"


@pytest.fixture(scope="module")
def scenarios():  # type: ignore[no-untyped-def]
    return ScenarioGenerator.load(ROOT / "data/scenarios")


def test_config_loads() -> None:
    cfg = load_deberta_config(CONFIG)
    assert cfg.name == "h6_deberta" and cfg.val_frac + cfg.test_frac < 1


def test_split_disjoint_complete_and_stratified(scenarios) -> None:  # type: ignore[no-untyped-def]
    split = split_scenarios(scenarios, seed=42, val_frac=0.15, test_frac=0.15)
    sets = {k: set(v) for k, v in split.items()}
    assert not (sets["train"] & sets["validation"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["validation"] & sets["test"])
    assert set().union(*sets.values()) == {sc.id for sc in scenarios}

    kind = {sc.id: scenario_kind(sc) for sc in scenarios}
    test_kinds = Counter(kind[i] for i in split["test"])
    all_kinds = Counter(kind.values())
    for k, n in all_kinds.items():  # her tür test'te ~%15 temsil edilir
        assert abs(test_kinds[k] - n * 0.15) <= 1


def test_split_deterministic_per_seed(scenarios) -> None:  # type: ignore[no-untyped-def]
    a = split_scenarios(scenarios, seed=42, val_frac=0.15, test_frac=0.15)
    b = split_scenarios(scenarios, seed=42, val_frac=0.15, test_frac=0.15)
    c = split_scenarios(scenarios, seed=7, val_frac=0.15, test_frac=0.15)
    assert a == b and a["test"] != c["test"]


def test_pair_rows_match_labels(scenarios) -> None:  # type: ignore[no-untyped-def]
    scs = scenarios[:20]
    labels = [lb for sc in scs for lb in sc.gold_labels]
    rows = pair_rows(scs, labels)
    assert len(rows) == len(labels)
    assert sum(r["label"] for r in rows) == sum(lb.has_conflict for lb in labels)

    msgs = {(sc.id, m.id): m for sc in scs for m in sc.user_messages()}
    for r in rows:
        a, b = (msgs[(r["scenario_id"], mid)] for mid in r["message_ids"])  # type: ignore[union-attr]
        assert a.turn < b.turn  # premise önce gelen mesaj
        assert r["premise"] == f"{a.user_id}: {a.text}"
        assert (r["label"] == 1) == (r["conflict_type"] != "none")

    sym = pair_rows(scs, labels, symmetric=True)
    assert len(sym) == 2 * len(rows)
    assert sym[1]["premise"] == sym[0]["hypothesis"]


def test_build_pair_dataset(scenarios) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("datasets")
    scs = scenarios[:60]
    labels = [lb for sc in scs for lb in sc.gold_labels]
    ds = build_pair_dataset(scs, labels, seed=42)
    n = {k: len(v) for k, v in ds.items()}
    assert set(n) == {"train", "validation", "test"}
    # train iki yönlü, diğerleri tek yönlü → toplam = len(labels) + |train etiketleri|
    assert n["validation"] + n["test"] + n["train"] // 2 == len(labels)
    test_ids = set(ds["test"]["scenario_id"])
    assert not test_ids & set(ds["train"]["scenario_id"])


def _session(sc):  # type: ignore[no-untyped-def]
    from mucon.schemas import Session

    return Session(
        id="t",
        scenario_id=sc.id,
        users=[p.user for p in sc.personas],
        messages=sc.user_messages(),
        constraints=list(sc.gold_constraints),
    )


def test_detect_thresholds_symmetric_scores(scenarios) -> None:  # type: ignore[no-untyped-def]
    from mucon.detect.deberta import DebertaNLIDetector

    sc = next(s for s in scenarios if any(lb.has_conflict for lb in s.gold_labels))
    gold = next(lb for lb in sc.gold_labels if lb.has_conflict)
    msgs = {m.id: m for m in sc.user_messages()}
    hot = {message_text_of(msgs[i]) for i in gold.message_ids}

    det = DebertaNLIDetector("fake", threshold=0.5)
    seen: list[tuple[str, str]] = []

    def fake_scores(pairs: list[tuple[str, str]]) -> list[float]:
        seen.extend(pairs)
        # yalnızca altın çifte bir yönde 0.9, ters yönde 0.3 → ortalama 0.6
        return [
            (0.9 if (p, h) == tuple(sorted(hot)) else 0.3) if {p, h} == hot else 0.0
            for p, h in pairs
        ]

    det.pair_scores = fake_scores  # type: ignore[method-assign]
    found = det.detect(_session(sc))
    n = len(sc.user_messages())
    assert len(seen) == n * (n - 1)  # her çift iki yönde
    assert [sorted(c.message_ids) for c in found] == [sorted(gold.message_ids)]
    assert found[0].confidence == pytest.approx(0.6)
    a, b = (msgs[i] for i in found[0].message_ids)
    assert a.turn < b.turn
    assert (found[0].type.value == "revision") == (a.user_id == b.user_id)

    det.threshold = 0.7
    assert det.detect(_session(sc)) == []


def message_text_of(m):  # type: ignore[no-untyped-def]
    from mucon.detect.deberta import message_text

    return message_text(m)


def test_split_filter_config() -> None:
    from pydantic import ValidationError

    from mucon.config import ExperimentConfig, load_experiment_config

    exp = load_experiment_config(ROOT / "configs/experiments/h6_detect_nli.yaml")
    assert exp.split == "test" and "deberta" in exp.detectors
    with pytest.raises(ValidationError):
        ExperimentConfig(name="x", strategies=["s0_naive"], detectors=["oracle"], split="test")


def test_best_threshold() -> None:
    from mucon.detect.deberta import best_threshold

    labels = [1, 1, 0, 0, 0]
    scores = [0.9, 0.6, 0.55, 0.2, 0.1]
    t, f1 = best_threshold(labels, scores)
    assert f1 == pytest.approx(1.0) and 0.55 < t <= 0.6
    assert best_threshold([1, 0], [0.0, 0.0]) == (0.5, 0.0)


def test_saved_threshold_used(tmp_path: Path) -> None:
    from mucon.detect.deberta import THRESHOLD_FILE, DebertaNLIDetector

    (tmp_path / THRESHOLD_FILE).write_text('{"threshold": 0.73}')
    assert DebertaNLIDetector(tmp_path).threshold == 0.73
    assert DebertaNLIDetector(tmp_path, threshold=0.4).threshold == 0.4
    assert DebertaNLIDetector("hub/model").threshold == 0.5
