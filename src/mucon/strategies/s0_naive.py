"""S0 — Naive: tüm mesajlar tek bağlamda, çakışmalar yok sayılır."""

from __future__ import annotations

from typing import ClassVar

from mucon.schemas import Action, ActionType, Conflict, Session
from mucon.strategies.base import CoordinationStrategy


class NaiveStrategy(CoordinationStrategy):
    """Çakışmalara bakmadan bütün kısıtlarla devam eder (planlayıcı hangisini sağlarsa)."""

    name: ClassVar[str] = "s0_naive"

    def resolve(self, session: Session, conflicts: list[Conflict]) -> Action:
        return Action(
            type=ActionType.PROCEED,
            active_constraint_ids=[c.id for c in session.constraints],
        )
