from pathlib import Path

import pytest

from mucon.detect.oracle import OracleDetector
from mucon.env.event_planning import VenueDB
from mucon.schemas import Scenario, Session
from mucon.sim.scenario_generator import ScenarioGenerator

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def db() -> VenueDB:
    return VenueDB.from_json(ROOT / "data/processed/venues.json")


@pytest.fixture(scope="module")
def scenarios() -> list[Scenario]:
    return ScenarioGenerator.load(ROOT / "data/scenarios")[50:90]


def test_oracle_matches_generator_labels(db: VenueDB, scenarios: list[Scenario]) -> None:
    det = OracleDetector(db)
    for sc in scenarios:
        session = Session(
            id="s",
            scenario_id=sc.id,
            users=[p.user for p in sc.personas],
            constraints=sc.gold_constraints,
        )
        found = {(frozenset(c.message_ids), c.type) for c in det.detect(session)}
        gold = {
            (frozenset(lb.message_ids), lb.conflict_type)
            for lb in sc.gold_labels
            if lb.has_conflict
        }
        assert found == gold, sc.id
