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
