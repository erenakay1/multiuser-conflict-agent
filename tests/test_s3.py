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
