from pathlib import Path

import pytest

from mucon.agent.planner_agent import PlannerAgent
from mucon.detect.oracle import OracleDetector
from mucon.env.event_planning import VenueDB
from mucon.extract.constraint_extractor import ConstraintExtractor
from mucon.llm.client import LLMClient, Provider
from mucon.schemas import ActionType, Message, MessageRole, Scenario, Session
from mucon.sim.episode import Episode
from mucon.sim.scenario_generator import ScenarioGenerator
from mucon.sim.simulated_user import SimulatedUser
from mucon.strategies import GroupVoteStrategy
from mucon.strategies.s4_group_vote import borda_count, majority_vote, parse_ballot
from tests.fakes import FakeOpenAI
from tests.strategy_fixtures import conflict, session_with

ROOT = Path(__file__).resolve().parents[1]
FRI, SAT, SUN = "2026-12-04", "2026-12-05", "2026-12-06"


def _say(s: Session, user: str, text: str) -> None:
    n = len(s.messages)
    s.messages.append(Message(id=f"r{n}", role=MessageRole.USER, user_id=user, turn=n, text=text))


def _agent(s: Session, text: str) -> None:
    n = len(s.messages)
    s.messages.append(Message(id=f"a{n}", role=MessageRole.AGENT, turn=n, text=text))


def test_majority_vote_and_tie() -> None:
    assert majority_vote({"u1": "A", "u2": "B", "u3": "B"}) == "B"
    assert majority_vote({"u1": "B", "u2": "A"}) == "A"  # eşitlik: alfabetik
    with pytest.raises(ValueError):
        majority_vote({})


def test_borda_count() -> None:
    scores = borda_count({"u1": ["A", "B", "C"], "u2": ["B", "C", "A"], "u3": ["B"]})
    assert scores == {"A": 2, "B": 5, "C": 1}
    assert borda_count({}) == {}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("VOTE: B", ["B"]),
        ("vote: B > A. A Friday would never work for me.", ["B", "A"]),
        ("I vote for option b, sorry!", ["B"]),
        ("Option A works, option C is my second choice", ["A", "C"]),
        ("VOTE: Z", []),
        ("I can't decide. A weekend is fine.", []),
        ("VOTE: A, A, B", ["A", "B"]),
    ],
)
def test_parse_ballot(text: str, expected: list[str]) -> None:
    assert parse_ballot(text, "ABC") == expected


def test_s4_revision_keeps_newest_without_vote() -> None:
    s = session_with([("u1", FRI), ("u1", SAT)])
    a = GroupVoteStrategy().resolve(s, [conflict("c1", "c2")])
    assert a.type == ActionType.APPLY_OVERRIDE and a.dropped_constraint_ids == ["c1"]


def test_s4_majority_vote_flow() -> None:
    s = session_with([("u1", FRI), ("u2", SAT), ("u3", SAT)])
    confs = [conflict("c1", "c2"), conflict("c1", "c3")]
    strat = GroupVoteStrategy("majority")
    a = strat.resolve(s, confs)
    assert a.type == ActionType.CALL_VOTE and a.is_interruption
    assert a.target_user_ids == [] and a.dropped_constraint_ids == []
    assert len(a.options) == 2  # u2 ve u3 aynı talep → tek seçenek
    assert "Option B (U2 & U3)" in a.message and "VOTE: A" in a.message
    _agent(s, a.message)
    _say(s, "u1", "VOTE: A")
    assert strat.resolve(s, confs).type == ActionType.PROCEED  # oylar bekleniyor
    _say(s, "u2", "VOTE: B")
    assert strat.resolve(s, confs).type == ActionType.PROCEED
    _say(s, "u3", "I vote for option B")
    done = strat.resolve(s, confs)
    assert done.type == ActionType.APPLY_OVERRIDE and done.dropped_constraint_ids == ["c1"]
    assert strat.n_votes == 1 and strat.n_abstained == 0


def test_s4_unparsed_reply_is_an_abstention() -> None:
    s = session_with([("u1", FRI), ("u2", SAT)])
    confs = [conflict("c1", "c2")]
    strat = GroupVoteStrategy()
    _agent(s, strat.resolve(s, confs).message)
    _say(s, "u1", "VOTE: A")
    strat.resolve(s, confs)
    _say(s, "u2", "no idea")
    done = strat.resolve(s, confs)
    assert done.dropped_constraint_ids == ["c2"]  # A: 1 oy, B: 0
    assert strat.n_abstained == 1


def test_s4_two_user_tie_keeps_last_instruction() -> None:
    s = session_with([("u1", FRI), ("u2", SAT)])
    confs = [conflict("c1", "c2")]
    strat = GroupVoteStrategy()
    _agent(s, strat.resolve(s, confs).message)
    _say(s, "u1", "VOTE: A")
    strat.resolve(s, confs)
    _say(s, "u2", "VOTE: B")
    assert strat.resolve(s, confs).dropped_constraint_ids == ["c1"]


def test_s4_borda_differs_from_majority() -> None:
    specs = [("u1", FRI), ("u2", FRI), ("u3", SAT), ("u4", SUN), ("u5", SUN)]
    ids = ["c1", "c2", "c3", "c4", "c5"]
    dates = dict(zip(ids, [d for _, d in specs], strict=True))
    confs = [conflict(a, b) for a in ids for b in ids if a < b and dates[a] != dates[b]]
    # A=cuma, B=cumartesi, C=pazar. İlk tercihler: A 2, C 2, B 1; herkesin ikincisi B.
    ballots = {
        "u1": "VOTE: A > B > C",
        "u2": "VOTE: A > B > C",
        "u3": "VOTE: B > A > C",
        "u4": "VOTE: C > B > A",
        "u5": "VOTE: C > B > A",
    }
    kept: dict[str, set[str]] = {}
    for method in ("majority", "borda"):
        s = session_with(specs)
        strat = GroupVoteStrategy(method)  # type: ignore[arg-type]
        a = strat.resolve(s, confs)
        assert len(a.options) == 3
        _agent(s, a.message)
        for u, text in ballots.items():
            _say(s, u, text)
            done = strat.resolve(s, confs)
        kept[method] = set(ids) - set(done.dropped_constraint_ids)
    assert kept["borda"] == {"c3"}  # Borda: A 5, B 6, C 4
    assert kept["majority"] == {"c4", "c5"}  # A-C eşit (2-2) → son talimat (pazar)


def test_s4_votes_once_then_applies_result() -> None:
    s = session_with([("u1", FRI), ("u2", SAT), ("u3", SAT)])
    confs = [conflict("c1", "c2"), conflict("c1", "c3")]
    strat = GroupVoteStrategy()
    _agent(s, strat.resolve(s, confs).message)
    for u, v in [("u1", "A"), ("u2", "B"), ("u3", "B")]:
        _say(s, u, f"VOTE: {v}")
        done = strat.resolve(s, confs)
    s.constraints[:] = [c for c in s.constraints if c.id not in done.dropped_constraint_ids]
    # kaybeden (u1) talebini yineler → yeni kısıt, aynı çakışma: yeniden oylama yok, u1 düşer
    _say(s, "u1", "I still want Friday")
    s.constraints.append(
        s.constraints[0].model_copy(
            update={
                "id": "c9",
                "user_id": "u1",
                "value": FRI,
                "source_message_id": s.messages[-1].id,
            }
        )
    )
    again = strat.resolve(s, [conflict("c9", "c2"), conflict("c9", "c3")])
    assert again.type == ActionType.APPLY_OVERRIDE and again.dropped_constraint_ids == ["c9"]
    assert strat.n_votes == 1


def test_s4_closes_when_replies_are_cut() -> None:
    s = session_with([("u1", FRI), ("u2", SAT), ("u3", SAT)])
    confs = [conflict("c1", "c2"), conflict("c1", "c3")]
    strat = GroupVoteStrategy()
    _agent(s, strat.resolve(s, confs).message)
    _say(s, "u2", "VOTE: B")
    assert strat.resolve(s, confs).type == ActionType.PROCEED
    _say(s, "u2", "anyone there?")  # ikinci mesaj: oylama eldeki oylarla kapanır
    assert strat.resolve(s, confs).dropped_constraint_ids == ["c1"]


def test_s4_invalid_method() -> None:
    with pytest.raises(ValueError):
        GroupVoteStrategy("random")  # type: ignore[arg-type]


def test_s4_episode_end_to_end() -> None:
    db = VenueDB.from_json(ROOT / "data/processed/venues.json")
    scenarios: list[Scenario] = ScenarioGenerator.load(ROOT / "data/scenarios")
    sc = next(
        s for s in scenarios if s.description.endswith("kind=direct") and len(s.personas) >= 3
    )
    # her kullanıcı için: oy mesajı + (yanıtın) kısıt çıkarma çıktısı
    replies = ["VOTE: A", '{"constraints": []}'] * len(sc.personas)
    fake = FakeOpenAI(replies)
    llm = LLMClient(Provider.OLLAMA, "m", client=fake)
    strat = GroupVoteStrategy()
    agent = PlannerAgent(llm, ConstraintExtractor(llm), OracleDetector(db), strat, db)
    users = [SimulatedUser(p, llm, seed=1, venue_db=db) for p in sc.personas]
    res = Episode(sc, agent, users, db).run(run_id="r", experiment="t", seed=1)
    assert res.error is None and res.task_success
    assert res.n_interruptions == 1 and strat.n_votes == 1 and strat.n_abstained == 0
    assert fake.replies == []
    assert any(a.type == ActionType.APPLY_OVERRIDE for a in agent.actions)
