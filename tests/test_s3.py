import json

from mucon.llm.client import LLMClient, Provider
from mucon.schemas import ActionType, ConflictType
from mucon.strategies import CompromiseStrategy
from tests.fakes import FakeOpenAI
from tests.strategy_fixtures import conflict, session_with


def _strategy(replies: list[str]) -> tuple[CompromiseStrategy, FakeOpenAI]:
    fake = FakeOpenAI(replies)
    return CompromiseStrategy(LLMClient(Provider.OLLAMA, "m", client=fake), seed=1), fake


def _proposal(yield_ids: list[str]) -> str:
    return json.dumps(
        {
            "message": "U1 and U2, how about Saturday the 5th, or Friday next time?",
            "options": ["Saturday, Dec 5", "Friday, Dec 4"],
            "yield_constraint_ids": yield_ids,
        }
    )


def test_s3_revision_keeps_newest_without_llm() -> None:
    s = session_with([("u1", "2026-12-04"), ("u1", "2026-12-05")])
    strat, fake = _strategy([])
    a = strat.resolve(s, [conflict("c1", "c2", ConflictType.REVISION)])
    assert a.type == ActionType.APPLY_OVERRIDE and a.dropped_constraint_ids == ["c1"]
    assert fake.calls == []


def test_s3_proposes_then_applies_yield() -> None:
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-05"), ("u3", "2026-12-06")])
    strat, fake = _strategy([_proposal(["c1"])])
    a = strat.resolve(s, [conflict("c1", "c2")])
    assert a.type == ActionType.PROPOSE_COMPROMISE and a.is_interruption
    assert a.target_user_ids == ["u1", "u2"] and a.dropped_constraint_ids == []
    assert len(a.options) == 2 and "Saturday" in a.message
    prompt = fake.calls[0]["messages"][-1]["content"]
    assert "c1" in prompt and "fine_dining: 900-2500 TL" in prompt
    # yanıtlardan sonra çakışma sürüyor → LLM'in seçtiği kişi (u1) esner, tekrar sorulmaz
    again = strat.resolve(s, [conflict("c1", "c2")])
    assert again.type == ActionType.APPLY_OVERRIDE and again.dropped_constraint_ids == ["c1"]
    assert len(fake.calls) == 1


def test_s3_invalid_yield_falls_back_to_last_wins() -> None:
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-05")])
    strat, _ = _strategy([_proposal(["c1", "c2"])])  # herkes esneyemez
    assert strat.resolve(s, [conflict("c1", "c2")]).type == ActionType.PROPOSE_COMPROMISE
    again = strat.resolve(s, [conflict("c1", "c2")])
    assert again.dropped_constraint_ids == ["c1"]  # son talimat (c2) kalır


def test_s3_llm_error_falls_back_to_last_wins() -> None:
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-05")])
    strat, _ = _strategy(["not json"] * 3)
    a = strat.resolve(s, [conflict("c1", "c2")])
    assert a.type == ActionType.APPLY_OVERRIDE and a.dropped_constraint_ids == ["c1"]
    assert strat.n_errors == 1


def test_s3_fairness_hint_counts_yields() -> None:
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-05")])
    strat, fake = _strategy([_proposal(["c1"])])
    strat.resolve(s, [conflict("c1", "c2")])
    strat.resolve(s, [conflict("c1", "c2")])  # u1 esnedi
    s2 = session_with([("u1", "2026-12-04"), ("u2", "2026-12-07")])
    s2.id = "s2"
    fake.replies.append(_proposal(["c2"]))
    strat.resolve(s2, [conflict("c1", "c2")])
    assert "U1: 1, U2: 0" in fake.calls[-1]["messages"][-1]["content"]


def _with_middle(yield_ids: list[str], middle: list[dict]) -> str:  # type: ignore[type-arg]
    d = json.loads(_proposal(yield_ids))
    d["compromise_constraints"] = middle
    return json.dumps(d)


def test_s3_applies_compromise_value_once() -> None:
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-06")])
    middle = [{"type": "date", "operator": "eq", "value": "2026-12-05", "strength": "hard"}]
    strat, _ = _strategy([_with_middle(["c1"], middle)])
    strat.resolve(s, [conflict("c1", "c2")])
    a = strat.resolve(s, [conflict("c1", "c2")])  # çakışma sürdü → orta değer
    assert a.type == ActionType.APPLY_OVERRIDE
    assert a.dropped_constraint_ids == ["c1", "c2"]
    assert [(c.user_id, c.value) for c in a.added_constraints] == [("agent", "2026-12-05")]
    assert a.added_constraints[0].id in a.active_constraint_ids
    assert strat.n_compromises_applied == 1


def test_s3_agent_constraint_loses_to_user() -> None:
    from mucon.schemas import Constraint, ConstraintType

    s = session_with([("u1", "2026-12-04")])
    s.constraints.append(
        Constraint(id="agent-k1", user_id="agent", type=ConstraintType.DATE, value="2026-12-05")
    )
    strat, fake = _strategy([])
    a = strat.resolve(s, [conflict("c1", "agent-k1")])
    assert a.dropped_constraint_ids == ["agent-k1"] and fake.calls == []


def test_s3_infeasible_compromise_falls_back_to_yield() -> None:
    from mucon.env.event_planning import VenueDB, generate_mock_venues

    db = VenueDB(generate_mock_venues(90, 1))
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-06")])
    bad = [{"type": "date", "operator": "eq", "value": "2030-01-01", "strength": "hard"}]
    fake = FakeOpenAI([_with_middle(["c2"], bad)])
    strat = CompromiseStrategy(LLMClient(Provider.OLLAMA, "m", client=fake), venue_db=db)
    strat.resolve(s, [conflict("c1", "c2")])
    a = strat.resolve(s, [conflict("c1", "c2")])
    assert a.added_constraints == [] and a.dropped_constraint_ids == ["c2"]


def test_planner_applies_added_constraints() -> None:
    from mucon.agent.planner_agent import PlannerAgent
    from mucon.env.event_planning import VenueDB, generate_mock_venues
    from mucon.schemas import Action, Constraint, ConstraintType, Message, MessageRole

    s = session_with([("u1", "2026-12-04")])
    extra = Constraint(id="agent-k1", user_id="agent", type=ConstraintType.DATE, value="2026-12-05")

    class Fixed:
        name = "fixed"

        def resolve(self, session, conflicts):  # type: ignore[no-untyped-def]
            return Action(
                type=ActionType.APPLY_OVERRIDE,
                dropped_constraint_ids=["c1"],
                added_constraints=[extra],
            )

    class NoDetect:
        name = "none"

        def detect(self, session):  # type: ignore[no-untyped-def]
            return []

    agent = PlannerAgent(None, None, NoDetect(), Fixed(), VenueDB(generate_mock_venues(90, 1)))  # type: ignore[arg-type]
    msg = Message(id="m9", role=MessageRole.USER, user_id="u1", turn=5, text="x")
    agent.on_message(s, msg, constraints=[])
    assert [c.id for c in s.constraints] == ["agent-k1"]


def test_s3_compromise_breaking_both_musts_is_rejected() -> None:
    from mucon.env.event_planning import VenueDB, generate_mock_venues

    db = VenueDB(generate_mock_venues(90, 1))
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-06")])  # ikisi de sert
    third = [{"type": "date", "operator": "eq", "value": "2026-12-05", "strength": "hard"}]
    fake = FakeOpenAI([_with_middle(["c2"], third)])
    strat = CompromiseStrategy(LLMClient(Provider.OLLAMA, "m", client=fake), venue_db=db)
    strat.resolve(s, [conflict("c1", "c2")])
    a = strat.resolve(s, [conflict("c1", "c2")])
    assert a.added_constraints == [] and a.dropped_constraint_ids == ["c2"]
    assert strat.n_compromises_applied == 0


def test_s3_compromise_keeping_one_side_is_applied() -> None:
    from mucon.env.event_planning import VenueDB, generate_mock_venues
    from mucon.schemas import Strength

    db = VenueDB(generate_mock_venues(90, 1))
    s = session_with([("u1", "2026-12-04"), ("u2", "2026-12-06")])
    s.constraints[1] = s.constraints[1].model_copy(update={"strength": Strength.SOFT})
    keep_u1 = [{"type": "date", "operator": "eq", "value": "2026-12-04", "strength": "hard"}]
    fake = FakeOpenAI([_with_middle(["c2"], keep_u1)])
    strat = CompromiseStrategy(LLMClient(Provider.OLLAMA, "m", client=fake), venue_db=db)
    strat.resolve(s, [conflict("c1", "c2")])
    a = strat.resolve(s, [conflict("c1", "c2")])
    assert len(a.added_constraints) == 1 and a.dropped_constraint_ids == ["c2"]  # c1 uyumlu, kalır
