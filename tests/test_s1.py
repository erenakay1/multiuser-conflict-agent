from mucon.schemas import ActionType
from mucon.strategies import LastWinsStrategy
from tests.strategy_fixtures import conflict, session_with


def test_s1_drops_older() -> None:
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-05"), ("u3", "2026-12-06")])
    a = LastWinsStrategy().resolve(s, [conflict("c2", "c1"), conflict("c3", "c2")])
    assert a.type == ActionType.APPLY_OVERRIDE
    assert a.dropped_constraint_ids == ["c1", "c2"] and a.active_constraint_ids == ["c3"]
    assert LastWinsStrategy().resolve(s, []).type == ActionType.PROCEED
