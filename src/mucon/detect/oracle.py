"""Ortam kahini (oracle) dedektörü: çakışma tanımını doğrudan ortam veritabanında uygular.

İki kısıt çakışır ⇔ ikisini birlikte sağlayan plan yoktur (`find_feasible_plan`). Bu, altın
etiketlerin tanımıyla aynıdır; bu yüzden kısıtlar doğru çıkarıldığında hatasızdır. Kullanım:
- H4'te stratejiler (S1/S2) dedektör hatasından bağımsız sınanır,
- H5'te kural tabanlı ve LLM dedektörleri için üst sınırdır.

Tür sınıflaması: aynı kullanıcı → REVISION; aynı öznitelik ve sıralı operatör (≤, ≥) →
RANGE; aynı öznitelik → DIRECT; farklı öznitelikler → INDIRECT.
"""

from __future__ import annotations

import itertools
from typing import ClassVar

from mucon.detect.base import ConflictDetector
from mucon.env.event_planning import VenueDB, find_feasible_plan
from mucon.schemas import Conflict, ConflictType, Constraint, Operator, Session

ORDERED_OPS: frozenset[Operator] = frozenset({Operator.LTE, Operator.GTE})


def classify(a: Constraint, b: Constraint) -> ConflictType:
    """Çakıştığı bilinen iki kısıtın türü (yukarıdaki kurallar)."""
    if a.user_id == b.user_id:
        return ConflictType.REVISION
    if a.type != b.type:
        return ConflictType.INDIRECT
    if a.operator in ORDERED_OPS or b.operator in ORDERED_OPS:
        return ConflictType.RANGE
    return ConflictType.DIRECT


def make_conflict(
    k: int, a: Constraint, b: Constraint, ctype: ConflictType, detector: str
) -> Conflict:
    """İki kısıttan `Conflict` kurar (mesaj id'leri kısıtların kaynak mesajlarından)."""
    msgs = [m for m in (a.source_message_id, b.source_message_id) if m is not None]
    return Conflict(
        id=f"{detector}-{k}",
        constraint_ids=[a.id, b.id],
        user_ids=sorted({a.user_id, b.user_id}),
        type=ctype,
        detector=detector,
        message_ids=msgs,
    )


def _key(c: Constraint) -> str:
    """Uygulanabilirlik yalnızca öznitelik, operatör ve değere bağlıdır."""
    return c.model_dump_json(include={"type", "operator", "value"})


class OracleDetector(ConflictDetector):
    name: ClassVar[str] = "oracle"

    def __init__(self, venue_db: VenueDB) -> None:
        self.db = venue_db
        self._cache: dict[frozenset[str], bool] = {}

    def feasible(self, *cs: Constraint) -> bool:
        """Kısıtları birlikte sağlayan bir plan var mı? (önbellekli)"""
        key = frozenset(_key(c) for c in cs)
        if key not in self._cache:
            self._cache[key] = find_feasible_plan(list(cs), self.db) is not None
        return self._cache[key]

    def detect(self, session: Session) -> list[Conflict]:
        """Birlikte sağlanamayan kısıt çiftleri. Tek başına sağlanamayan kısıt (ör. yanlış
        çıkarılmış) kullanıcılar arası çakışma sayılmaz ve atlanır."""
        ok = [c for c in session.constraints if self.feasible(c)]
        out: list[Conflict] = []
        for a, b in itertools.combinations(ok, 2):
            if not self.feasible(a, b):
                out.append(make_conflict(len(out) + 1, a, b, classify(a, b), self.name))
        return out
