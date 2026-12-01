"""Kural tabanlı dedektör: çıkarılmış kısıtları çiftler halinde karşılaştırır.

Mekan veritabanına bakmaz; yalnızca öznitelik alanlarını ve ortamın sağduyu kurallarını bilir:
- **Aynı öznitelik:** iki kısıtın izin verdiği değer kümeleri ayrıksa çakışma vardır.
  Kategorik öznitelikler (tarih, saat, konum, etkinlik, erişim) için değer kümesi alanın tüm
  değerleri üzerinden, sayısal öznitelikler (bütçe, kapasite) için aralık olarak hesaplanır.
  Diyet küme değerlidir: bir taraf X'i isteyip diğeri X'i yasaklarsa çakışma vardır.
- **Farklı öznitelik (INDIRECT):** etkinlik ile diyet / erişim / bütçe / kapasite arasında,
  izin verilen her etkinlik türü için kural ihlal ediliyorsa (ör. vegan + steakhouse, 400 TL
  bütçe + fine dining).
- **Tür:** aynı kullanıcı → REVISION; aynı öznitelik ve sıralı operatör (≤, ≥) → RANGE;
  aynı öznitelik → DIRECT; farklı öznitelik → INDIRECT.
"""

from __future__ import annotations

import itertools
import math
from typing import ClassVar

from mucon.detect.base import ConflictDetector
from mucon.detect.oracle import ORDERED_OPS, make_conflict
from mucon.env.event_planning import (
    ACTIVITIES,
    EXCLUDED_DIETS,
    INACCESSIBLE_ACTIVITIES,
    LOCATIONS,
    TIME_SLOTS,
    planning_window,
)
from mucon.schemas import Conflict, ConflictType, Constraint, ConstraintType, Operator, Session

T = ConstraintType
Op = Operator
NUMERIC: frozenset[ConstraintType] = frozenset({T.BUDGET, T.CAPACITY})


def _values(c: Constraint) -> list[str]:
    v = c.value
    return [str(x).lower() for x in v] if isinstance(v, list) else [str(v).lower()]


def _bool(v: object) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _domain(ctype: ConstraintType, dates: list[str]) -> list[str]:
    match ctype:
        case T.DATE:
            return dates
        case T.TIME:
            return list(TIME_SLOTS)
        case T.LOCATION:
            return [x.lower() for x in LOCATIONS]
        case T.ACTIVITY:
            return list(ACTIVITIES)
        case T.ACCESSIBILITY:
            return ["true", "false"]
    return []


def allowed(c: Constraint, dates: list[str]) -> set[str] | None:
    """Kategorik kısıtın izin verdiği değerler (alan dışı/tanımsız kısıtta None)."""
    dom = _domain(c.type, dates)
    if not dom:
        return None
    vals = (
        ["true" if _bool(x) else "false" for x in _values(c)]
        if c.type == T.ACCESSIBILITY
        else _values(c)
    )
    match c.operator:
        case Op.EQ | Op.IN:
            return {x for x in dom if x in vals}
        case Op.NEQ | Op.NOT_IN:
            return {x for x in dom if x not in vals}
        case Op.LTE:
            return {x for x in dom if x <= vals[0]}
        case Op.GTE:
            return {x for x in dom if x >= vals[0]}
    return None


def interval(c: Constraint) -> tuple[float, float] | None:
    """Sayısal kısıtın aralığı [alt, üst]; NEQ/NOT_IN ya da sayı olmayan değerde None."""
    try:
        vals = [float(x) for x in _values(c)]
    except ValueError:
        return None
    match c.operator:
        case Op.EQ:
            return vals[0], vals[0]
        case Op.IN:
            return min(vals), max(vals)
        case Op.LTE:
            return -math.inf, vals[0]
        case Op.GTE:
            return vals[0], math.inf
    return None


def _diet_conflict(a: Constraint, b: Constraint) -> bool:
    req = {Op.EQ, Op.IN}
    forbid = {Op.NEQ, Op.NOT_IN}
    if a.operator in req and b.operator in forbid:
        vals = set(_values(a))
        # EQ: tümü gerekli; IN: biri yeterli → yalnızca tek seçenek kaldıysa çakışır
        need = vals if a.operator == Op.EQ or len(vals) == 1 else None
        return need is not None and bool(need & set(_values(b)))
    if b.operator in req and a.operator in forbid:
        return _diet_conflict(b, a)
    return False


def _activity_violates(activity: str, other: Constraint) -> bool:
    """`activity` türündeki hiçbir mekan `other` kısıtını sağlayamaz mı?"""
    (pmin, pmax), (_, cmax) = ACTIVITIES[activity]
    match other.type:
        case T.DIET if other.operator in (Op.EQ, Op.IN):
            excluded = EXCLUDED_DIETS.get(activity, frozenset())
            wanted = set(_values(other))
            # EQ: istenen her diyet sunulmalı; IN: en az biri yeterli
            return bool(wanted & excluded) if other.operator == Op.EQ else wanted <= excluded
        case T.ACCESSIBILITY if other.operator == Op.EQ:
            return _bool(other.value) and activity in INACCESSIBLE_ACTIVITIES
        case T.BUDGET:
            iv = interval(other)
            return iv is not None and (iv[1] < pmin or iv[0] > pmax)
        case T.CAPACITY:
            iv = interval(other)
            return iv is not None and iv[0] > cmax
    return False


class RuleBasedDetector(ConflictDetector):
    name: ClassVar[str] = "rule_based"

    def __init__(self, dates: list[str] | None = None) -> None:
        self.dates = dates or planning_window()

    def detect(self, session: Session) -> list[Conflict]:
        out: list[Conflict] = []
        for a, b in itertools.combinations(session.constraints, 2):
            ctype = self.compare(a, b)
            if ctype is not None:
                out.append(make_conflict(len(out) + 1, a, b, ctype, self.name))
        return out

    def conflicts(self, a: Constraint, b: Constraint) -> bool:
        """İki kısıt kurallara göre birlikte sağlanamaz mı?"""
        if a.type == b.type:
            if a.type == T.DIET:
                return _diet_conflict(a, b)
            if a.type in NUMERIC:
                ia, ib = interval(a), interval(b)
                return ia is not None and ib is not None and max(ia[0], ib[0]) > min(ia[1], ib[1])
            sa, sb = allowed(a, self.dates), allowed(b, self.dates)
            return sa is not None and sb is not None and not (sa & sb)
        if b.type == T.ACTIVITY:
            a, b = b, a
        if a.type != T.ACTIVITY:
            return False
        acts = allowed(a, self.dates)
        return bool(acts) and all(_activity_violates(x, b) for x in acts or ())

    def compare(self, a: Constraint, b: Constraint) -> ConflictType | None:
        """İki kısıt çakışıyorsa türünü, çakışmıyorsa None döndürür."""
        if not self.conflicts(a, b):
            return None
        if a.user_id == b.user_id:
            return ConflictType.REVISION
        if a.type != b.type:
            return ConflictType.INDIRECT
        if a.operator in ORDERED_OPS or b.operator in ORDERED_OPS:
            return ConflictType.RANGE
        return ConflictType.DIRECT
