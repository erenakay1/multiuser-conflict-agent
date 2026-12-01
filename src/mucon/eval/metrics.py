"""Değerlendirme metrikleri: görev başarısı, P/R/F1, adalet, kesinti, maliyet."""

from __future__ import annotations

from pydantic import BaseModel

from mucon.env.event_planning import VenueDB, satisfies
from mucon.schemas import (
    Action,
    Conflict,
    ConflictLabel,
    Constraint,
    EventPlan,
    Scenario,
    Strength,
    TokenUsage,
)


class PRF1(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


def plan_is_valid(plan: EventPlan, db: VenueDB) -> bool:
    """Plan uygulanabilir mi: mekan var, seçilen tarihte müsait ve başlangıç saati belli."""
    if plan.venue_id is None or plan.date is None or plan.start_time is None:
        return False
    try:
        venue = db.get(plan.venue_id)
    except KeyError:
        return False
    return plan.date in venue.available_dates


def satisfaction(plan: EventPlan, preferences: list[Constraint], db: VenueDB) -> float:
    """Ağırlıklı kısıt sağlama oranı, [0, 1]. Tercih yoksa 1.0; geçersiz plan 0.0."""
    total = sum(c.weight for c in preferences)
    if total == 0:
        return 1.0
    if not plan_is_valid(plan, db):
        return 0.0
    return sum(c.weight for c in preferences if satisfies(plan, c, db)) / total


def task_success(plan: EventPlan, scenario: Scenario, db: VenueDB) -> bool:
    """Plan geçerli ve kullanıcıların nihai (gizli) sert kısıtları sağlanıyor mu?

    Çakışan bir çiftin iki tarafını birden sağlayan plan tanım gereği yoktur. Bu yüzden altın
    etikette çakışan çiftlerin **en az bir tarafı** sağlanmalıdır; çakışmaya karışmayan tüm
    sert kısıtlar ise sağlanmalıdır. Revizyonla geçersizleşen eski talimat nihai tercihlerde
    olmadığından yeni talimat tek başına sağlanmalıdır.
    """
    if not plan_is_valid(plan, db):
        return False
    final = {c.source_message_id: c for p in scenario.personas for c in p.hidden_preferences}
    pairs = [
        (final[a], final[b])
        for lb in scenario.gold_labels
        if lb.has_conflict
        for a, b in [lb.message_ids[:2]]
        if a in final and b in final
    ]
    in_pair = {c.id for pair in pairs for c in pair}
    for c in final.values():
        if c.id not in in_pair and c.strength == Strength.HARD and not satisfies(plan, c, db):
            return False
    return all(satisfies(plan, a, db) or satisfies(plan, b, db) for a, b in pairs)


def prf1(predicted: list[Conflict], gold: list[ConflictLabel]) -> PRF1:
    """Mesaj çifti düzeyinde precision/recall/F1."""
    # TODO(H5): P/R/F1 — mesaj çifti eşleştirme
    raise NotImplementedError


def fairness_min(satisfaction: dict[str, float]) -> float:
    """En az memnun kullanıcının memnuniyeti (egaliter / maximin)."""
    # TODO(H8): metrikler
    raise NotImplementedError


def fairness_gap(satisfaction: dict[str, float]) -> float:
    """Kullanıcılar arası memnuniyet farkı (max − min)."""
    # TODO(H8): metrikler
    raise NotImplementedError


def interruptions(actions: list[Action]) -> int:
    """Kullanıcıyı bölen eylem sayısı (soru, uzlaşma önerisi, oylama)."""
    # TODO(H8): Action.is_interruption sayımı
    raise NotImplementedError


def cost(usage: TokenUsage, *, usd_per_1k_prompt: float, usd_per_1k_completion: float) -> float:
    """Token kullanımının USD maliyeti."""
    # TODO(H8): maliyet hesabı
    raise NotImplementedError
