from mucon.schemas import ActionType
from mucon.strategies import NaiveStrategy
from tests.strategy_fixtures import conflict, session_with


def test_s0_proceeds_with_everything() -> None:
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-05")])
    a = NaiveStrategy().resolve(s, [conflict("c1", "c2")])
    assert a.type == ActionType.PROCEED
    assert a.active_constraint_ids == ["c1", "c2"] and a.dropped_constraint_ids == []
    assert not a.is_interruption
