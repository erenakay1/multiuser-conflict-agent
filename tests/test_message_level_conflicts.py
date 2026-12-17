"""Mesaj düzeyindeki dedektörlerin (zero-shot LLM, DeBERTa) stratejilerle birlikte kullanımı."""

from pathlib import Path
from typing import ClassVar

from mucon.agent.planner_agent import PlannerAgent
from mucon.detect.base import ConflictDetector
from mucon.detect.deberta import DebertaNLIDetector
from mucon.detect.llm_zero_shot import LLMZeroShotDetector
from mucon.detect.oracle import OracleDetector
from mucon.env.event_planning import VenueDB
from mucon.extract.constraint_extractor import ConstraintExtractor
from mucon.llm.client import LLMClient, Provider
from mucon.schemas import (
    ActionType,
    Conflict,
    ConflictType,
    Constraint,
    ConstraintType,
    Message,
    MessageRole,
    Session,
    User,
)
from mucon.strategies import LastWinsStrategy
from tests.fakes import FakeOpenAI

ROOT = Path(__file__).resolve().parents[1]


class PairDetector(ConflictDetector):
    """m1 × m2 çiftini her turda çakışma olarak bildirir (mesaj düzeyi, tüm kısıtlarla)."""

    name: ClassVar[str] = "fake_pairs"
    message_level: ClassVar[bool] = True

    def detect(self, session: Session) -> list[Conflict]:
        ids = {m.id for m in session.messages}
        if not {"m1", "m2"} <= ids:
            return []
        cons = [c.id for c in session.constraints if c.source_message_id in ("m1", "m2")]
        return [
            Conflict(
                id="x",
                constraint_ids=cons if len(cons) >= 2 else [],
                user_ids=["u1", "u2"],
                type=ConflictType.DIRECT,
                detector=self.name,
                message_ids=["m1", "m2"],
            )
        ]


def _c(cid: str, user: str, t: ConstraintType, value: str, msg: str) -> Constraint:
    return Constraint(id=cid, user_id=user, type=t, value=value, source_message_id=msg)


def _msg(mid: str, user: str, turn: int) -> Message:
    return Message(id=mid, role=MessageRole.USER, user_id=user, turn=turn, text=mid)


def _agent(detector: ConflictDetector) -> PlannerAgent:
    db = VenueDB.from_json(ROOT / "data/processed/venues.json")
    llm = LLMClient(Provider.OLLAMA, "m", client=FakeOpenAI([]))
    return PlannerAgent(llm, ConstraintExtractor(llm), detector, LastWinsStrategy(), db)


def test_detector_flags() -> None:
    assert LLMZeroShotDetector.message_level and DebertaNLIDetector.message_level
    assert not OracleDetector.message_level


def test_message_level_conflict_is_narrowed_and_resolved_once() -> None:
    agent = _agent(PairDetector())
    s = Session(id="s", scenario_id="sc", users=[User(id="u1", name="A"), User(id="u2", name="B")])
    T = ConstraintType
    first = [_c("c1", "u1", T.DATE, "2026-12-04", "m1"), _c("c2", "u1", T.DIET, "vegan", "m1")]
    agent.on_message(s, _msg("m1", "u1", 0), constraints=first)
    a = agent.on_message(
        s, _msg("m2", "u2", 1), constraints=[_c("c3", "u2", T.DATE, "2026-12-05", "m2")]
    )
    # ortak öznitelik tarih: yalnızca eski tarih düşer, diyet kısıtı kalır
    assert a.type == ActionType.APPLY_OVERRIDE and a.dropped_constraint_ids == ["c1"]
    assert [c.id for c in s.constraints] == ["c2", "c3"]
    # dedektör aynı mesaj çiftini yine bildirir; çift çözüldüğü için başka kısıt düşmez
    b = agent.on_message(
        s, _msg("m3", "u2", 2), constraints=[_c("c4", "u2", T.LOCATION, "Kadıköy", "m3")]
    )
    assert b.type == ActionType.PROCEED and [c.id for c in s.constraints] == ["c2", "c3", "c4"]


def test_message_level_conflict_without_constraints_does_not_crash() -> None:
    agent = _agent(PairDetector())
    s = Session(id="s", scenario_id="sc", users=[User(id="u1", name="A"), User(id="u2", name="B")])
    agent.on_message(s, _msg("m1", "u1", 0), constraints=[])
    a = agent.on_message(s, _msg("m2", "u2", 1), constraints=[])
    assert a.type == ActionType.PROCEED and len(agent.conflicts) == 1


def test_indirect_message_level_conflict_keeps_all_constraints() -> None:
    agent = _agent(PairDetector())
    s = Session(id="s", scenario_id="sc", users=[User(id="u1", name="A"), User(id="u2", name="B")])
    T = ConstraintType
    agent.on_message(s, _msg("m1", "u1", 0), constraints=[_c("c1", "u1", T.DIET, "vegan", "m1")])
    a = agent.on_message(
        s, _msg("m2", "u2", 1), constraints=[_c("c2", "u2", T.ACTIVITY, "steakhouse", "m2")]
    )
    assert a.dropped_constraint_ids == ["c1"]  # farklı öznitelikler: son talimat geçerli
