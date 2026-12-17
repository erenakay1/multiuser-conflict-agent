"""Değerlendirme metrikleri: görev başarısı, P/R/F1, adalet, kesinti, maliyet."""

from __future__ import annotations

from pydantic import BaseModel

from mucon.env.event_planning import VenueDB, satisfies
from mucon.schemas import (
    Action,
    Conflict,
    ConflictLabel,
    ConflictType,
    Constraint,
    ConstraintType,
    EventPlan,
    Operator,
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


TIME_TOLERANCE_H = 4.0  # dereceli memnuniyet: bu kadar saat sapmada saat kısıtının puanı 0 olur


def _hours(value: object) -> float:
    h, m = str(value).split(":")[:2]
    return int(h) + int(m) / 60


def graded_score(
    plan: EventPlan,
    constraint: Constraint,
    db: VenueDB,
    *,
    time_tolerance_h: float = TIME_TOLERANCE_H,
) -> float:
    """Tek kısıtın dereceli sağlanma puanı, [0, 1] (ek metrik; ikili `satisfies`'ın yumuşatılmışı).

    Sağlanan kısıt 1.0 alır. Sağlanmayan kısıt yalnızca **sayısal sınır** ise (`lte`/`gte`)
    kısmi puan alır; sapma büyüdükçe puan doğrusal düşer:
    - bütçe ve kapasite: 1 − |gerçek − istenen| / istenen (istenenin %100'ü kadar sapmada 0),
    - saat: 1 − saat farkı / `time_tolerance_h`.
    Tarih, konum, diyet, erişilebilirlik, etkinlik türü ve `eq`/`neq`/`in` kısıtları ikilidir
    (sağlanmıyorsa 0): "yalnızca salı günü boşum" için çarşamba yarım çözüm değildir.
    """
    if satisfies(plan, constraint, db):
        return 1.0
    c = constraint
    if c.operator not in (Operator.LTE, Operator.GTE) or plan.venue_id is None:
        return 0.0
    try:
        venue = db.get(plan.venue_id)
        if c.type == ConstraintType.BUDGET:
            wanted = float(c.value)  # type: ignore[arg-type]
            deviation = abs(venue.price_per_person - wanted) / wanted
        elif c.type == ConstraintType.CAPACITY:
            wanted = float(c.value)  # type: ignore[arg-type]
            deviation = abs(venue.capacity - wanted) / wanted
        elif c.type == ConstraintType.TIME and plan.start_time is not None:
            deviation = abs(_hours(plan.start_time) - _hours(c.value)) / time_tolerance_h
        else:
            return 0.0
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return 0.0
    return min(1.0, max(0.0, 1.0 - deviation))


def graded_satisfaction(plan: EventPlan, preferences: list[Constraint], db: VenueDB) -> float:
    """Ağırlıklı **dereceli** kısıt sağlama oranı, [0, 1] (`satisfaction` ile aynı kurallar)."""
    total = sum(c.weight for c in preferences)
    if total == 0:
        return 1.0
    if not plan_is_valid(plan, db):
        return 0.0
    return sum(c.weight * graded_score(plan, c, db) for c in preferences) / total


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


PairKey = tuple[str, frozenset[str]]  # (senaryo id, {mesaj id, mesaj id})


def predicted_pairs(scenario_id: str, conflicts: list[Conflict]) -> dict[PairKey, ConflictType]:
    """Dedektör çıktısı → {(senaryo, mesaj çifti): tür}. Tek mesaj içi çakışmalar atlanır."""
    out: dict[PairKey, ConflictType] = {}
    for c in conflicts:
        msgs = frozenset(c.message_ids)
        if len(msgs) == 2:
            out.setdefault((scenario_id, msgs), c.type)
    return out


def gold_pairs(labels: list[ConflictLabel]) -> dict[PairKey, ConflictType]:
    """Altın etiketler → {(senaryo, mesaj çifti): tür} (yalnızca çakışanlar)."""
    return {
        (lb.scenario_id, frozenset(lb.message_ids)): lb.conflict_type
        for lb in labels
        if lb.has_conflict and lb.conflict_type is not None
    }


def _prf(tp: int, n_pred: int, n_gold: int) -> PRF1:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return PRF1(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0, support=n_gold)


def prf1(predicted: dict[PairKey, ConflictType], gold: dict[PairKey, ConflictType]) -> PRF1:
    """Mesaj çifti düzeyinde precision/recall/F1 (tür eşleşmesi aranmaz)."""
    return _prf(len(predicted.keys() & gold.keys()), len(predicted), len(gold))


class DetectionReport(BaseModel):
    """Bir dedektörün değerlendirmesi."""

    overall: PRF1
    typed: PRF1  # çift + tür birlikte doğru
    recall_by_type: dict[str, float]  # altın türe göre çift bulunma oranı
    support_by_type: dict[str, int]
    type_accuracy: float  # doğru bulunan çiftlerde tür doğruluğu
    n_scenarios: int


def detection_report(
    predicted: dict[PairKey, ConflictType], gold: dict[PairKey, ConflictType], n_scenarios: int
) -> DetectionReport:
    tp = predicted.keys() & gold.keys()
    typed_tp = sum(predicted[k] == gold[k] for k in tp)
    by_type: dict[str, list[bool]] = {}
    for k, t in gold.items():
        by_type.setdefault(t.value, []).append(k in predicted)
    return DetectionReport(
        overall=prf1(predicted, gold),
        typed=_prf(typed_tp, len(predicted), len(gold)),
        recall_by_type={t: sum(v) / len(v) for t, v in sorted(by_type.items())},
        support_by_type={t: len(v) for t, v in sorted(by_type.items())},
        type_accuracy=typed_tp / len(tp) if tp else 0.0,
        n_scenarios=n_scenarios,
    )


def fairness_min(satisfaction: dict[str, float]) -> float:
    """En az memnun kullanıcının memnuniyeti (egaliter / maximin). Kullanıcı yoksa 0.0."""
    return min(satisfaction.values(), default=0.0)


def fairness_gap(satisfaction: dict[str, float]) -> float:
    """Kullanıcılar arası memnuniyet farkı (max − min). Kullanıcı yoksa 0.0."""
    if not satisfaction:
        return 0.0
    return max(satisfaction.values()) - min(satisfaction.values())


def interruptions(actions: list[Action]) -> int:
    """Kullanıcıyı bölen eylem sayısı (soru, uzlaşma önerisi, oylama)."""
    return sum(a.is_interruption for a in actions)


def cost(usage: TokenUsage, *, usd_per_1k_prompt: float, usd_per_1k_completion: float) -> float:
    """Token kullanımının USD maliyeti."""
    return (
        usage.prompt_tokens * usd_per_1k_prompt + usage.completion_tokens * usd_per_1k_completion
    ) / 1000
