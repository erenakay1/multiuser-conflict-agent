from pathlib import Path

import pytest

from mucon.env.event_planning import VenueDB, find_feasible_plan, planning_window
from mucon.eval.metrics import plan_is_valid, satisfaction, task_success
from mucon.schemas import Constraint, ConstraintType, EventPlan, Operator, Scenario
from mucon.sim.scenario_generator import ScenarioGenerator

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def db() -> VenueDB:
    return VenueDB.from_json(ROOT / "data/processed/venues.json")


@pytest.fixture(scope="module")
def scenarios() -> list[Scenario]:
    return ScenarioGenerator.load(ROOT / "data/scenarios")[:40]


def _c(cid: str, t: ConstraintType, op: Operator, v: str) -> Constraint:
    return Constraint(id=cid, user_id="u1", type=t, operator=op, value=v)


def test_plan_validity(db: VenueDB) -> None:
    v = next(x for x in db.venues if len(x.available_dates) < len(planning_window()))
    d0 = v.available_dates[0]
    missing = next(d for d in planning_window() if d not in v.available_dates)
    assert plan_is_valid(EventPlan(venue_id=v.id, date=d0, start_time="19:00"), db)
    assert not plan_is_valid(EventPlan(venue_id=v.id, date=d0), db)
    assert not plan_is_valid(EventPlan(venue_id="nope", date=d0, start_time="19:00"), db)
    assert not plan_is_valid(EventPlan(venue_id=v.id, date=missing, start_time="19:00"), db)


def test_satisfaction_weighted(db: VenueDB) -> None:
    v = db.venues[0]
    plan = EventPlan(venue_id=v.id, date=v.available_dates[0], start_time="19:00")
    ok = _c("a", ConstraintType.LOCATION, Operator.EQ, v.location)
    bad = _c("b", ConstraintType.LOCATION, Operator.NEQ, v.location).model_copy(
        update={"weight": 3.0}
    )
    assert satisfaction(plan, [ok, bad], db) == pytest.approx(0.25)
    assert satisfaction(plan, [], db) == 1.0
    assert satisfaction(EventPlan(), [ok], db) == 0.0


def test_task_success_on_generated_scenarios(db: VenueDB, scenarios: list[Scenario]) -> None:
    for sc in scenarios:
        final = [c for p in sc.personas for c in p.hidden_preferences]
        conflict = any(lb.has_conflict for lb in sc.gold_labels)
        kind = sc.description.split("kind=")[1]
        if kind != "revision" and conflict:
            # çakışan çiftin bir tarafını bırakınca uygulanabilir plan bulunur → başarı
            lb = next(lb for lb in sc.gold_labels if lb.has_conflict)
            keep = [c for c in final if c.source_message_id != lb.message_ids[0]]
        else:
            keep = final
        plan = find_feasible_plan(keep, db)
        assert plan is not None, sc.id
        assert task_success(plan, sc, db), sc.id
        assert not task_success(EventPlan(), sc, db)


def test_prf1_and_report() -> None:
    from mucon.eval.metrics import detection_report, gold_pairs, predicted_pairs, prf1
    from mucon.schemas import Conflict, ConflictLabel, ConflictType

    D, R = ConflictType.DIRECT, ConflictType.RANGE
    gold = gold_pairs(
        [
            ConflictLabel(
                scenario_id="s1",
                message_ids=["m1", "m2"],
                has_conflict=True,
                conflict_type=D,
                annotator="g",
            ),
            ConflictLabel(
                scenario_id="s1", message_ids=["m1", "m3"], has_conflict=False, annotator="g"
            ),
            ConflictLabel(
                scenario_id="s2",
                message_ids=["m2", "m4"],
                has_conflict=True,
                conflict_type=R,
                annotator="g",
            ),
        ]
    )
    pred = predicted_pairs(
        "s1",
        [
            Conflict(id="1", message_ids=["m2", "m1"], user_ids=["u"], type=R, detector="x"),
            Conflict(id="2", message_ids=["m1", "m3"], user_ids=["u"], type=D, detector="x"),
            Conflict(
                id="3",
                message_ids=["m1", "m1"],
                user_ids=["u"],
                type=D,
                detector="x",
                constraint_ids=["a", "b"],
            ),
        ],
    )
    score = prf1(pred, gold)
    assert (score.precision, score.recall, score.support) == (0.5, 0.5, 2)
    rep = detection_report(pred, gold, 2)
    assert rep.recall_by_type == {"direct": 1.0, "range": 0.0}
    assert rep.type_accuracy == 0.0 and rep.typed.precision == 0.0


def test_fairness_interruptions_and_cost() -> None:
    from mucon.eval.metrics import cost, fairness_gap, fairness_min, interruptions
    from mucon.schemas import Action, ActionType, TokenUsage

    sat = {"u1": 1.0, "u2": 0.25, "u3": 0.5}
    assert fairness_min(sat) == 0.25 and fairness_gap(sat) == 0.75
    assert fairness_min({}) == 0.0 and fairness_gap({}) == 0.0
    actions = [
        Action(type=ActionType.PROCEED),
        Action(type=ActionType.CALL_VOTE),
        Action(type=ActionType.APPLY_OVERRIDE),
        Action(type=ActionType.ASK_CLARIFICATION),
        Action(type=ActionType.PROPOSE_COMPROMISE),
    ]
    assert interruptions(actions) == 3
    usage = TokenUsage(prompt_tokens=2000, completion_tokens=500)
    assert cost(usage, usd_per_1k_prompt=0.1, usd_per_1k_completion=0.4) == pytest.approx(0.4)
