from pathlib import Path

import pytest

from mucon.agent.planner_agent import PlannerAgent
from mucon.detect.oracle import OracleDetector
from mucon.env.event_planning import VenueDB
from mucon.extract.constraint_extractor import ConstraintExtractor
from mucon.llm.client import LLMClient, Provider
from mucon.schemas import ActionType, Scenario
from mucon.sim.episode import Episode
from mucon.sim.scenario_generator import ScenarioGenerator
from mucon.sim.simulated_user import SimulatedUser
from mucon.strategies import HierarchyStrategy, LastWinsStrategy, NaiveStrategy
from mucon.strategies.base import CoordinationStrategy
from tests.fakes import FakeOpenAI

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def db() -> VenueDB:
    return VenueDB.from_json(ROOT / "data/processed/venues.json")


@pytest.fixture(scope="module")
def scenarios() -> list[Scenario]:
    return ScenarioGenerator.load(ROOT / "data/scenarios")


def kind(sc: Scenario) -> str:
    return sc.description.split("kind=")[1]


def _episode(
    sc: Scenario, strategy: CoordinationStrategy, db: VenueDB, replies: list[str]
) -> tuple[Episode, FakeOpenAI]:
    fake = FakeOpenAI(replies)
    llm = LLMClient(Provider.OLLAMA, "m", client=fake)
    agent = PlannerAgent(llm, ConstraintExtractor(llm), OracleDetector(db), strategy, db)
    users = [SimulatedUser(p, llm, seed=1, venue_db=db) for p in sc.personas]
    return Episode(sc, agent, users, db, gold_constraints=True), fake


def test_no_conflict_scenario_succeeds_for_all_strategies(
    db: VenueDB, scenarios: list[Scenario]
) -> None:
    sc = next(s for s in scenarios if kind(s) == "near_miss")
    for strat in (NaiveStrategy(), LastWinsStrategy(), HierarchyStrategy()):
        ep, fake = _episode(sc, strat, db, [])
        res = ep.run(run_id="r", experiment="t", seed=1)
        assert res.error is None and res.task_success, strat.name
        assert res.n_interruptions == 0 and fake.calls == []
        assert all(v == 1.0 for v in res.user_satisfaction.values())


def test_s1_resolves_direct_conflict_without_llm(db: VenueDB, scenarios: list[Scenario]) -> None:
    sc = next(s for s in scenarios if kind(s) == "direct")
    ep, _ = _episode(sc, LastWinsStrategy(), db, [])
    res = ep.run(run_id="r", experiment="t", seed=1)
    assert res.task_success and res.usage.total_tokens == 0
    assert len(res.detected_conflicts) == 1 and res.detected_conflicts[0].type == "direct"
    assert any(a.type == ActionType.APPLY_OVERRIDE for a in ep.agent.actions)


def test_s2_asks_and_users_reply(db: VenueDB, scenarios: list[Scenario]) -> None:
    sc = next(s for s in scenarios if kind(s) == "direct")
    # 2 simüle kullanıcı yanıtı + her yanıt için 1 çıkarıcı çağrısı (boş kısıt)
    replies = ["I still prefer my option.", '{"constraints": []}'] * 2
    ep, fake = _episode(sc, HierarchyStrategy(), db, replies)
    res = ep.run(run_id="r", experiment="t", seed=1)
    assert res.error is None and res.n_interruptions == 1 and res.task_success
    texts = [m.id for m in ep.session.messages]
    assert any(i.startswith("a") for i in texts) and sum(i.startswith("r") for i in texts) == 2
    assert res.usage.total_tokens == 4 * 15 and fake.replies == []
