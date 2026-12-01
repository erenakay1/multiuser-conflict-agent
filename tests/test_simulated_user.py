from pathlib import Path

from mucon.env.event_planning import VenueDB
from mucon.llm.client import LLMClient, Provider
from mucon.schemas import Action, ActionType, EventPlan, Session, Strength
from mucon.sim.scenario_generator import ScenarioGenerator
from mucon.sim.simulated_user import SimulatedUser
from mucon.sim.templates import describe
from tests.fakes import FakeOpenAI

ROOT = Path(__file__).resolve().parents[1]


def _setup(replies: list[str]) -> tuple[SimulatedUser, Session, FakeOpenAI, VenueDB]:
    db = VenueDB.from_json(ROOT / "data/processed/venues.json")
    sc = next(
        s
        for s in ScenarioGenerator.load(ROOT / "data/scenarios")
        if any(c.strength == Strength.SOFT for p in s.personas for c in p.hidden_preferences)
    )
    persona = next(
        p for p in sc.personas if any(c.strength == Strength.SOFT for c in p.hidden_preferences)
    )
    fake = FakeOpenAI(replies)
    user = SimulatedUser(persona, LLMClient(Provider.OLLAMA, "m", client=fake), seed=3, venue_db=db)
    session = Session(id="s", scenario_id=sc.id, users=[p.user for p in sc.personas])
    return user, session, fake, db


def test_opening_and_prompt_contents() -> None:
    user, session, fake, _ = _setup(['"Friday works for me."'])
    m = user.opening_message(session)
    assert m.text == "Friday works for me." and m.user_id == user.user_id and m.id == "m1"
    system = fake.calls[0]["messages"][0]["content"]
    assert "nice-to-have" in system and user.persona.user.name in system
    assert fake.calls[0]["seed"] == 3


def test_respond_only_when_targeted() -> None:
    user, session, fake, _ = _setup(["Fine, Saturday then."])
    proceed = Action(type=ActionType.PROCEED)
    assert user.respond(session, proceed) is None
    other = Action(type=ActionType.ASK_CLARIFICATION, message="?", target_user_ids=["nobody"])
    assert user.respond(session, other) is None
    ask = Action(type=ActionType.ASK_CLARIFICATION, message='Pick "a" or b', target_user_ids=[])
    m = user.respond(session, ask)
    assert m is not None and m.text == "Fine, Saturday then." and len(fake.calls) == 1


def test_satisfaction_bounds() -> None:
    user, _, _, db = _setup([])
    assert user.satisfaction(EventPlan()) == 0.0
    v = db.venues[0]
    s = user.satisfaction(EventPlan(venue_id=v.id, date=v.available_dates[0], start_time="19:00"))
    assert 0.0 <= s <= 1.0


def test_describe() -> None:
    user, _, _, _ = _setup([])
    assert all(describe(c) for c in user.persona.hidden_preferences)
