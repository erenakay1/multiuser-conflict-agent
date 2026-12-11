"""S3 — LLM ile uzlaştırma (eşit yetkili kullanıcılar için; karar 0002).

Farklı kullanıcıların kısıtları çakıştığında LLM, ortam bilgisine (mekan türleri, fiyat ve
kapasite aralıkları, tarih penceresi) dayanarak somut bir uzlaşma önerisi yazar ve agent bunu
yalnızca çakışan kullanıcılara sunar (PROPOSE_COMPROMISE). Kullanıcılar yanıtlarında kendi
taleplerini değiştirirse bu bir revizyondur ve çakışma kendiliğinden çözülür.

Kurallar (S2 ile karşılaştırılabilir olsun diye aynı iskelet):
- aynı kullanıcının iki kısıtı çakışıyorsa (revizyon) → yeni talimat geçerli, LLM çağrılmaz;
- aynı çakışma (kullanıcılar + öznitelikler) için en fazla bir kez öneri yapılır;
- öneriden sonra çakışma sürüyorsa LLM'in "anlaşılamazsa kim esnesin" kararı uygulanır
  (o kullanıcıların çakışan kısıtları düşer); bu karar geçersizse son talimat geçerli.
LLM'e her kullanıcının bu oturumda daha önce kaç kez esnediği de verilir (adalet ipucu).
"""

from __future__ import annotations

from collections import Counter
from typing import ClassVar

from mucon.env.event_planning import (
    ACTIVITIES,
    EXCLUDED_DIETS,
    INACCESSIBLE_ACTIVITIES,
    planning_window,
)
from mucon.llm.client import ChatMessage, LLMClient, LLMError
from mucon.schemas import (
    Action,
    ActionType,
    CompromiseProposal,
    Conflict,
    Constraint,
    Session,
    Strength,
)
from mucon.sim.templates import describe
from mucon.strategies.base import (
    CoordinationStrategy,
    by_id,
    constraint_order,
    newest,
    proceed_or_override,
)

ConflictKey = tuple[str, frozenset[str], frozenset[str]]

PROMPT = """You are the assistant of a group of friends with EQUAL say, planning one event \
(one venue, one date, one start time). Some requirements conflict: no plan satisfies all of \
them. Propose a fair compromise to the people involved.

Facts about venues:
{facts}
Dates in the planning window: {dates}

All current requirements (id, person, strength, requirement, their words):
{constraints}

Conflicting requirements:
{conflicts}

Times each person has already given something up in this chat: {yielded}

Write ONE short, friendly group-chat message (2-3 sentences) addressed to {names} that offers \
1-2 concrete options (a middle value, an alternative that keeps both people's core need, or \
taking turns). Prefer options that keep every MUST-HAVE of others intact. Do not take sides \
by default; if someone must give something up, prefer the person who has given up less so far \
and the requirement that is only a nice-to-have.

Return JSON: {{"message": "...", "options": ["...", "..."], "yield_constraint_ids": \
[ids from the conflicting requirements to drop if they cannot agree; never all of them]}}"""


def _facts() -> str:
    lines = [
        f"- {a}: {p[0]}-{p[1]} TL per person, {c[0]}-{c[1]} people"
        for a, (p, c) in ACTIVITIES.items()
    ]
    for act, diets in EXCLUDED_DIETS.items():
        lines.append(f"- {act} never offers {', '.join(sorted(diets))} options")
    for act in sorted(INACCESSIBLE_ACTIVITIES):
        lines.append(f"- {act} is never wheelchair accessible")
    return "\n".join(lines)


class CompromiseStrategy(CoordinationStrategy):
    name: ClassVar[str] = "s3_compromise"

    def __init__(
        self, llm: LLMClient, *, dates: list[str] | None = None, seed: int | None = None
    ) -> None:
        self.llm = llm
        self.dates = dates or planning_window()
        self.seed = seed
        self.n_errors = 0
        self._proposed: dict[ConflictKey, frozenset[str]] = {}  # anahtar → esneyecek kullanıcılar
        self._yielded: Counter[str] = Counter()

    def _key(self, session: Session, cons: dict[str, Constraint], ids: list[str]) -> ConflictKey:
        return (
            session.id,
            frozenset(cons[i].user_id for i in ids),
            frozenset(cons[i].type.value for i in ids),
        )

    def _line(self, c: Constraint, names: dict[str, str]) -> str:
        strength = "MUST-HAVE" if c.strength == Strength.HARD else "nice-to-have"
        said = f' — "{c.raw_text}"' if c.raw_text else ""
        return f"- {c.id} | {names.get(c.user_id, c.user_id)} | {strength} | {describe(c)}{said}"

    def propose(self, session: Session, conflicts: list[list[str]]) -> CompromiseProposal | None:
        """Çakışan kısıt grupları için LLM önerisi; geçerli çıktı yoksa None."""
        cons = by_id(session)
        names = {u.id: u.name for u in session.users}
        involved = sorted({cons[i].user_id for ids in conflicts for i in ids})
        prompt = PROMPT.format(
            facts=_facts(),
            dates=", ".join(self.dates),
            constraints="\n".join(self._line(c, names) for c in session.constraints),
            conflicts="\n".join(
                " vs ".join(f"{i} ({names.get(cons[i].user_id, '?')})" for i in ids)
                for ids in conflicts
            ),
            yielded=", ".join(f"{names.get(u, u)}: {self._yielded[u]}" for u in involved),
            names=" and ".join(names.get(u, u) for u in involved),
        )
        try:
            return self.llm.structured(
                [ChatMessage(role="user", content=prompt)], CompromiseProposal, seed=self.seed
            )
        except LLMError:
            self.n_errors += 1
            return None

    def _drop(self, dropped: set[str], ids: list[str], cons: dict[str, Constraint]) -> None:
        new = [i for i in ids if i not in dropped]
        dropped.update(new)
        self._yielded.update(cons[i].user_id for i in new)

    def resolve(self, session: Session, conflicts: list[Conflict]) -> Action:
        cons = by_id(session)
        dropped: set[str] = set()
        pending: list[tuple[ConflictKey, list[str]]] = []
        for conf in conflicts:
            ids = [i for i in conf.constraint_ids if i in cons]
            if len(ids) < 2 or set(ids) & dropped:
                continue
            owners = {cons[i].user_id for i in ids}
            if len(owners) == 1:  # revizyon: yeni talimat geçerli
                dropped.update(newest(session, conf)[1])
                continue
            key = self._key(session, cons, ids)
            if key in self._proposed:  # öneri yapıldı, çakışma sürüyor → esneme kararı
                losers = self._proposed[key]
                lose = [i for i in ids if cons[i].user_id in losers]
                if not lose or len(lose) == len(ids):
                    lose = newest(session, conf)[1]
                self._drop(dropped, lose, cons)
            elif key not in (k for k, _ in pending):
                pending.append((key, ids))

        if not pending:
            return proceed_or_override(session, dropped)
        proposal = self.propose(session, [ids for _, ids in pending])
        if proposal is None or not proposal.message.strip():
            order = constraint_order(session)
            for key, ids in pending:  # LLM yok → son talimat (S1), tekrar sorma
                self._proposed[key] = frozenset()
                keep = max(ids, key=lambda i: order.get(i, (-1, -1)))
                self._drop(dropped, [i for i in ids if i != keep], cons)
            return proceed_or_override(session, dropped)

        yield_ids = set(proposal.yield_constraint_ids)
        targets: set[str] = set()
        for key, ids in pending:
            losers = {cons[i].user_id for i in ids if i in yield_ids}
            if len(losers) == len({cons[i].user_id for i in ids}):
                losers = set()  # herkes esneyemez → sonra son talimat
            self._proposed[key] = frozenset(losers)
            targets.update(cons[i].user_id for i in ids)
        return Action(
            type=ActionType.PROPOSE_COMPROMISE,
            message=proposal.message.strip(),
            active_constraint_ids=[c.id for c in session.constraints if c.id not in dropped],
            dropped_constraint_ids=sorted(dropped),
            target_user_ids=sorted(targets),
            options=[o for o in proposal.options if o.strip()],
        )
