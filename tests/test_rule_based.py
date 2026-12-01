from pathlib import Path

import pytest

from mucon.detect.rule_based import RuleBasedDetector
from mucon.schemas import Constraint, ConstraintType, ConstraintValue, Operator, Scenario, Session
from mucon.sim.scenario_generator import ScenarioGenerator

ROOT = Path(__file__).resolve().parents[1]
T, Op = ConstraintType, Operator


def c(t: ConstraintType, op: Operator, v: ConstraintValue, user: str = "u1") -> Constraint:
    return Constraint(id="x", user_id=user, type=t, operator=op, value=v)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (c(T.DATE, Op.EQ, "2026-12-04"), c(T.DATE, Op.EQ, "2026-12-05", "u2"), "direct"),
        (c(T.DATE, Op.EQ, "2026-12-04"), c(T.DATE, Op.NEQ, "2026-12-04", "u2"), "direct"),
        (c(T.DATE, Op.EQ, "2026-12-04"), c(T.DATE, Op.EQ, "2026-12-05"), "revision"),
        (c(T.BUDGET, Op.LTE, 500), c(T.BUDGET, Op.GTE, 800, "u2"), "range"),
        (c(T.TIME, Op.GTE, "19:00"), c(T.TIME, Op.LTE, "17:00", "u2"), "range"),
        (c(T.TIME, Op.EQ, "19:00"), c(T.TIME, Op.EQ, "20:00", "u2"), "direct"),
        (c(T.DIET, Op.EQ, "vegan"), c(T.ACTIVITY, Op.EQ, "steakhouse", "u2"), "indirect"),
        (c(T.BUDGET, Op.LTE, 400.0), c(T.ACTIVITY, Op.EQ, "fine_dining", "u2"), "indirect"),
        (c(T.ACCESSIBILITY, Op.EQ, True), c(T.ACTIVITY, Op.EQ, "rooftop_bar", "u2"), "indirect"),
        (c(T.CAPACITY, Op.GTE, 15), c(T.ACTIVITY, Op.EQ, "escape_room", "u2"), "indirect"),
        (c(T.DIET, Op.EQ, "vegan"), c(T.DIET, Op.NEQ, "vegan", "u2"), "direct"),
        # çıkarıcı tek değeri liste olarak yazabilir (in ["vegan"])
        (c(T.DIET, Op.IN, ["vegan"]), c(T.ACTIVITY, Op.EQ, "steakhouse", "u2"), "indirect"),
        (c(T.DIET, Op.IN, ["vegan"]), c(T.DIET, Op.NEQ, "vegan", "u2"), "direct"),
        (c(T.DIET, Op.IN, ["vegan", "halal"]), c(T.ACTIVITY, Op.EQ, "steakhouse", "u2"), None),
        # zor negatifler (near-miss) ve ilgisiz çiftler
        (c(T.BUDGET, Op.LTE, 500), c(T.BUDGET, Op.LTE, 800, "u2"), None),
        (c(T.DATE, Op.EQ, "2026-12-04"), c(T.DATE, Op.IN, ["2026-12-04", "2026-12-06"]), None),
        (c(T.DATE, Op.EQ, "2026-12-04"), c(T.DATE, Op.NEQ, "2026-12-05", "u2"), None),
        (c(T.LOCATION, Op.EQ, "Kadıköy"), c(T.LOCATION, Op.NEQ, "Şişli", "u2"), None),
        (c(T.TIME, Op.GTE, "18:00"), c(T.TIME, Op.LTE, "20:00", "u2"), None),
        (c(T.DIET, Op.EQ, "vegan"), c(T.DIET, Op.EQ, "halal", "u2"), None),
        (c(T.DIET, Op.EQ, "halal"), c(T.ACTIVITY, Op.EQ, "steakhouse", "u2"), None),
        (c(T.BUDGET, Op.LTE, 1000), c(T.ACTIVITY, Op.EQ, "fine_dining", "u2"), None),
        (c(T.DATE, Op.EQ, "2026-12-04"), c(T.LOCATION, Op.EQ, "Kadıköy", "u2"), None),
    ],
)
def test_compare(a: Constraint, b: Constraint, expected: str | None) -> None:
    det = RuleBasedDetector()
    assert det.compare(a, b) == expected
    assert det.compare(b, a) == expected


def test_matches_generator_labels_on_gold_constraints() -> None:
    scenarios: list[Scenario] = ScenarioGenerator.load(ROOT / "data/scenarios")
    det = RuleBasedDetector()
    for sc in scenarios:
        session = Session(
            id="s",
            scenario_id=sc.id,
            users=[p.user for p in sc.personas],
            constraints=sc.gold_constraints,
        )
        found = {(frozenset(x.message_ids), x.type) for x in det.detect(session)}
        gold = {
            (frozenset(lb.message_ids), lb.conflict_type)
            for lb in sc.gold_labels
            if lb.has_conflict
        }
        assert found == gold, sc.id
