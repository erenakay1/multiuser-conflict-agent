"""Koordinasyon stratejisi arayüzü ve stratejilerin ortak yardımcıları."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from mucon.schemas import Action, ActionType, Conflict, Constraint, Session


class CoordinationStrategy(ABC):
    """Tespit edilen çakışmalara karşı agent'ın ne yapacağına karar verir.

    Agent `Action.dropped_constraint_ids` içindeki kısıtları oturumdan çıkarır;
    `active_constraint_ids` planlamada kullanılacak kısıtlardır.
    """

    name: ClassVar[str]

    @abstractmethod
    def resolve(self, session: Session, conflicts: list[Conflict]) -> Action:
        """Oturum durumu ve çakışmalara göre bir sonraki `Action`'ı döndürür."""


def constraint_order(session: Session) -> dict[str, tuple[int, int]]:
    """Kısıt id → (kaynak mesajın turu, oturumdaki sıra); büyük olan daha yenidir."""
    turns = {m.id: m.turn for m in session.messages}
    return {
        c.id: (turns.get(c.source_message_id or "", -1), k)
        for k, c in enumerate(session.constraints)
    }


def by_id(session: Session) -> dict[str, Constraint]:
    return {c.id: c for c in session.constraints}


def newest(session: Session, conflict: Conflict) -> tuple[str, list[str]]:
    """Çakışmadaki en yeni kısıt id'si ve geri kalanlar (eskiler)."""
    order = constraint_order(session)
    ids = sorted(conflict.constraint_ids, key=lambda i: order.get(i, (-1, -1)))
    return ids[-1], ids[:-1]


def proceed_or_override(session: Session, dropped: set[str], message: str = "") -> Action:
    """Düşürülen kısıt yoksa PROCEED, varsa APPLY_OVERRIDE eylemi."""
    active = [c.id for c in session.constraints if c.id not in dropped]
    return Action(
        type=ActionType.APPLY_OVERRIDE if dropped else ActionType.PROCEED,
        message=message,
        active_constraint_ids=active,
        dropped_constraint_ids=sorted(dropped),
    )
