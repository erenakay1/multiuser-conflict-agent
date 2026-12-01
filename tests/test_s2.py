from mucon.schemas import ActionType, ConflictType
from mucon.strategies import HierarchyStrategy
from tests.strategy_fixtures import conflict, session_with


def test_s2_higher_rank_wins() -> None:
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-05")], ranks={"u1": 2})
    a = HierarchyStrategy().resolve(s, [conflict("c1", "c2")])
    assert a.type == ActionType.APPLY_OVERRIDE and a.dropped_constraint_ids == ["c2"]


def test_s2_revision_keeps_newest() -> None:
    s = session_with([("u1", "2026-12-04"), ("u1", "2026-12-05")])
    a = HierarchyStrategy().resolve(s, [conflict("c1", "c2", ConflictType.REVISION)])
    assert a.type == ActionType.APPLY_OVERRIDE and a.dropped_constraint_ids == ["c1"]


def test_s2_equal_rank_asks_once_then_last_wins() -> None:
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-05"), ("u3", "2026-12-05")])
    strat = HierarchyStrategy()
    a = strat.resolve(s, [conflict("c1", "c2")])
    assert a.type == ActionType.ASK_CLARIFICATION and a.is_interruption
    assert a.target_user_ids == ["u1", "u2"] and a.dropped_constraint_ids == []
    assert "U1" in a.message and len(a.options) == 2
    again = strat.resolve(s, [conflict("c1", "c2")])
    assert again.type == ActionType.APPLY_OVERRIDE and again.dropped_constraint_ids == ["c1"]
