"""S2 — Yetki hiyerarşisi (baseline; Fan et al. 2026, Yang et al. 2026).

Çakışmada `User.rank` değeri yüksek olan kullanıcının kısıtı kazanır (APPLY_OVERRIDE).
Literatürde eşit yetki için kural yoktur; bizim eklentimiz (karar 0002 §1):
- en yüksek rank'te birden fazla kullanıcının kısıtı çakışıyorsa → ASK_CLARIFICATION
  (yalnızca o kullanıcılara sorulur),
- aynı kullanıcının iki kısıtı çakışıyorsa (revizyon) → yeni talimat geçerli,
- aynı çakışma (kullanıcılar + öznitelikler) için en fazla bir kez sorulur; yanıtlardan sonra
  çakışma sürüyorsa son talimat geçerli sayılır (S1'e düşülür).
"""

from __future__ import annotations

from typing import ClassVar

from mucon.schemas import Action, ActionType, Conflict, Session
from mucon.strategies.base import CoordinationStrategy, by_id, newest, proceed_or_override

ConflictKey = tuple[str, frozenset[str], frozenset[str]]


class HierarchyStrategy(CoordinationStrategy):
    name: ClassVar[str] = "s2_hierarchy"

    def __init__(self) -> None:
        self._asked: set[ConflictKey] = set()

    def resolve(self, session: Session, conflicts: list[Conflict]) -> Action:
        cons = by_id(session)
        rank = {u.id: u.rank for u in session.users}
        names = {u.id: u.name for u in session.users}
        dropped: set[str] = set()
        ask: list[Conflict] = []
        for conf in conflicts:
            ids = [i for i in conf.constraint_ids if i in cons]
            if len(ids) < 2 or set(ids) & dropped:
                continue
            owners = {i: cons[i].user_id for i in ids}
            if len(set(owners.values())) == 1:  # revizyon: yeni talimat geçerli
                dropped.update(newest(session, conf)[1])
                continue
            top = max(rank.get(u, 0) for u in owners.values())
            winners = [i for i in ids if rank.get(owners[i], 0) == top]
            if len({owners[i] for i in winners}) == 1:  # tek üst yetkili kazanır
                dropped.update(i for i in ids if i not in winners)
                continue
            key = (
                session.id,
                frozenset(owners[i] for i in winners),
                frozenset(cons[i].type.value for i in winners),
            )
            if key in self._asked:  # zaten soruldu, çakışma sürüyor → son talimat
                dropped.update(newest(session, conf)[1])
            else:
                self._asked.add(key)
                ask.append(conf)

        if not ask:
            return proceed_or_override(session, dropped)
        targets = sorted({cons[i].user_id for conf in ask for i in conf.constraint_ids})
        options = [
            f"{names.get(cons[i].user_id, cons[i].user_id)}: {cons[i].raw_text or cons[i].value}"
            for conf in ask
            for i in conf.constraint_ids
        ]
        who = " and ".join(names.get(u, u) for u in targets)
        text = (
            f"{who}, your requests conflict and I can't satisfy both: "
            + "; ".join(f'"{o}"' for o in options)
            + ". Could you agree on one option?"
        )
        return Action(
            type=ActionType.ASK_CLARIFICATION,
            message=text,
            active_constraint_ids=[c.id for c in session.constraints if c.id not in dropped],
            dropped_constraint_ids=sorted(dropped),
            target_user_ids=targets,
            options=options,
        )
