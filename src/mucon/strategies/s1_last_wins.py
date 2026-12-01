"""S1 — Son talimat geçerli: çakışan kısıtlardan en son gelen tutulur."""

from __future__ import annotations

from typing import ClassVar

from mucon.schemas import Action, Conflict, Session
from mucon.strategies.base import CoordinationStrategy, newest, proceed_or_override


class LastWinsStrategy(CoordinationStrategy):
    """Her çakışmada daha eski mesajdan gelen kısıt(lar) düşürülür; kullanıcıya sorulmaz."""

    name: ClassVar[str] = "s1_last_wins"

    def resolve(self, session: Session, conflicts: list[Conflict]) -> Action:
        dropped: set[str] = set()
        for c in conflicts:
            dropped.update(newest(session, c)[1])
        return proceed_or_override(session, dropped)
