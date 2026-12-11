"""Planlama agent'ı: çıkar → tespit et → koordine et → (araçlarla) planla.

Her kullanıcı mesajında: kısıtlar çıkarılır (ya da altın kısıtlar verilir), dedektör oturumdaki
çakışmaları bulur, strateji bir `Action` döndürür. Strateji düşürdüğü kısıtları oturumdan
çıkarır; kesintili eylemlerde (soru, uzlaşma, oylama) agent mesajı sohbete eklenir.

`finalize` deterministiktir: araçlarla (mekan arama, müsaitlik) adayları gezer ve aktif
kısıtlardan en çok sert kısıtı, eşitlikte en çok yumuşak ağırlığı sağlayan planı seçer.
LLM'li bir planlayıcı yerine bu seçim, stratejiler arasındaki farkın planlayıcı hatasıyla
karışmaması içindir. Çakışan iki kısıt aktif kalırsa (S0) hangisinin sağlanacağını mekan
sırası belirler; bu, çakışmayı fark etmeden birini sessizce seçen naive davranışı modeller.
"""

from __future__ import annotations

from mucon.agent.tools import check_availability, search_venues
from mucon.detect.base import ConflictDetector
from mucon.env.event_planning import TIME_SLOTS, VenueDB, satisfies
from mucon.extract.constraint_extractor import ConstraintExtractor
from mucon.llm.client import LLMClient
from mucon.schemas import (
    Action,
    Conflict,
    Constraint,
    EventPlan,
    Message,
    MessageRole,
    Session,
    Strength,
)
from mucon.strategies.base import CoordinationStrategy


class PlannerAgent:
    """Çok kullanıcılı oturumda etkinlik planlayan agent."""

    def __init__(
        self,
        llm: LLMClient,
        extractor: ConstraintExtractor,
        detector: ConflictDetector,
        strategy: CoordinationStrategy,
        venue_db: VenueDB,
        *,
        max_steps: int = 8,
    ) -> None:
        self.llm = llm
        self.extractor = extractor
        self.detector = detector
        self.strategy = strategy
        self.venue_db = venue_db
        self.max_steps = max_steps
        self.actions: list[Action] = []
        self.conflicts: dict[frozenset[str], Conflict] = {}  # oturum boyunca tespit edilenler
        self.n_extraction_errors = 0

    def on_message(
        self, session: Session, message: Message, *, constraints: list[Constraint] | None = None
    ) -> Action:
        """Yeni kullanıcı mesajını işler ve agent'ın eylemini döndürür.

        `constraints` verilirse (altın kısıtlar) çıkarıcı çağrılmaz.
        """
        session.messages.append(message)
        if constraints is None:
            extracted = self.extractor.extract_safe(message, session)
            if extracted is None:
                self.n_extraction_errors += 1
            constraints = extracted or []
        session.constraints.extend(constraints)

        conflicts = self.detector.detect(session)
        for c in conflicts:
            self.conflicts.setdefault(frozenset(c.constraint_ids), c)
        action = self.strategy.resolve(session, conflicts)
        dropped = set(action.dropped_constraint_ids)
        if dropped:
            session.constraints[:] = [c for c in session.constraints if c.id not in dropped]
        session.constraints.extend(action.added_constraints)
        if action.is_interruption:
            session.messages.append(
                Message(
                    id=f"a{len(self.actions) + 1}",
                    role=MessageRole.AGENT,
                    turn=len(session.messages),
                    text=action.message,
                )
            )
        self.actions.append(action)
        return action

    def finalize(self, session: Session) -> EventPlan:
        """Aktif kısıtlarla en iyi planı seçer (sert kısıt sayısı, sonra yumuşak ağırlık)."""
        hard = [c for c in session.constraints if c.strength == Strength.HARD]
        soft = [c for c in session.constraints if c.strength == Strength.SOFT]
        best: EventPlan | None = None
        best_score: tuple[int, float] = (-1, -1.0)
        for venue in search_venues(self.venue_db):
            for d in venue.available_dates:
                if not check_availability(self.venue_db, venue.id, d):
                    continue
                for t in TIME_SLOTS:
                    plan = EventPlan(
                        venue_id=venue.id,
                        date=d,
                        start_time=t,
                        budget_per_person=venue.price_per_person,
                    )
                    score = (
                        sum(satisfies(plan, c, self.venue_db) for c in hard),
                        sum(c.weight for c in soft if satisfies(plan, c, self.venue_db)),
                    )
                    if score > best_score:
                        best, best_score = plan, score
                        if score == (len(hard), sum(c.weight for c in soft)):
                            return plan
        return best or EventPlan()
