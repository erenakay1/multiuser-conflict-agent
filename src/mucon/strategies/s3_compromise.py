"""S3 — LLM ile uzlaştırma (eşit yetkili kullanıcılar için; karar 0002).

Farklı kullanıcıların kısıtları çakıştığında LLM, ortam bilgisine (mekan türleri, fiyat ve
kapasite aralıkları, tarih penceresi) dayanarak somut bir uzlaşma önerisi yazar ve agent bunu
yalnızca çakışan kullanıcılara sunar (PROPOSE_COMPROMISE). Kullanıcılar yanıtlarında kendi
taleplerini değiştirirse bu bir revizyondur ve çakışma kendiliğinden çözülür.

Kurallar (S2 ile karşılaştırılabilir olsun diye aynı iskelet):
- aynı kullanıcının iki kısıtı çakışıyorsa (revizyon) → yeni talimat geçerli, LLM çağrılmaz;
- aynı çakışma (kullanıcılar + öznitelikler) için en fazla bir kez öneri yapılır;
- öneriden sonra çakışma sürüyorsa önce LLM'in orta değeri (`compromise_constraints`) denenir:
  agent kısıtı olarak eklenir ve onunla uyuşmayan çakışan kısıtlar düşer — yalnızca diğer
  sert kısıtlarla ortamda uygulanabiliyor ve çakışan sert kısıtlardan esneme seçeneği kadarını
  koruyorsa (venue_db verilmişse kontrol edilir; memnuniyet ikili olduğu için iki tarafı birden
  bozan bir orta yol, birinin esnemesinden kötüdür);
- orta değer yoksa/uygulanamazsa LLM'in "kim esnesin" kararı, o da geçersizse son talimat;
- agent'ın eklediği bir orta değer sonradan bir kullanıcı talimatıyla çakışırsa kullanıcı kazanır.
LLM'e her kullanıcının bu oturumda daha önce kaç kez esnediği de verilir (adalet ipucu).
"""

from __future__ import annotations

from collections import Counter
from typing import ClassVar

from mucon.env.event_planning import (
    ACTIVITIES,
    DIETS,
    EXCLUDED_DIETS,
    INACCESSIBLE_ACTIVITIES,
    LOCATIONS,
    TIME_SLOTS,
    VenueDB,
    find_feasible_plan,
    planning_window,
)
from mucon.llm.client import ChatMessage, LLMClient, LLMError
from mucon.schemas import (
    Action,
    ActionType,
    CompromiseProposal,
    Conflict,
    Constraint,
    ExtractedConstraint,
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
AGENT_USER = "agent"  # agent'ın eklediği uzlaşma kısıtlarının sahibi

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
taking turns). Only suggest things that exist in the facts above. Prefer options that keep \
every MUST-HAVE of others intact. Do not take sides by default; if someone must give something \
up, prefer the person who has given up less so far and the requirement that is only a \
nice-to-have.

Also give the compromise as structured requirements that will REPLACE the conflicting ones if \
the people cannot agree (e.g. a budget between the two limits, a third district, another day \
in the window). Value formats: date "YYYY-MM-DD", time "HH:MM", budget/capacity numbers, \
location / diet / activity names exactly as listed; operators: eq, neq, lte, gte, in, not_in.

Return JSON: {{"message": "...", "options": ["...", "..."], \
"compromise_constraints": [{{"type": ..., "operator": ..., "value": ..., "strength": "hard"}}], \
"yield_constraint_ids": [ids from the conflicting requirements to drop if even the compromise \
does not work; never all of them]}}"""


def _facts() -> str:
    lines = [
        f"- {a}: {p[0]}-{p[1]} TL per person, {c[0]}-{c[1]} people"
        for a, (p, c) in ACTIVITIES.items()
    ]
    for act, diets in EXCLUDED_DIETS.items():
        lines.append(f"- {act} never offers {', '.join(sorted(diets))} options")
    for act in sorted(INACCESSIBLE_ACTIVITIES):
        lines.append(f"- {act} is never wheelchair accessible")
    lines.append(f"- districts (the only ones): {', '.join(LOCATIONS)}")
    lines.append(f"- diet options: {', '.join(DIETS)}")
    lines.append(f"- start times: {TIME_SLOTS[0]}-{TIME_SLOTS[-1]}, on the hour")
    return "\n".join(lines)


class CompromiseStrategy(CoordinationStrategy):
    name: ClassVar[str] = "s3_compromise"

    def __init__(
        self,
        llm: LLMClient,
        *,
        dates: list[str] | None = None,
        seed: int | None = None,
        venue_db: VenueDB | None = None,
    ) -> None:
        self.llm = llm
        self.dates = dates or planning_window()
        self.seed = seed
        self.venue_db = venue_db
        self.n_errors = 0
        self.n_compromises_applied = 0
        # anahtar → (esneyecek kullanıcılar, orta değer kısıtları)
        self._proposed: dict[ConflictKey, tuple[frozenset[str], list[ExtractedConstraint]]] = {}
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

    def _compromise(
        self,
        session: Session,
        ids: list[str],
        extracted: list[ExtractedConstraint],
        dropped: set[str],
        n_kept_by_yield: int,
    ) -> tuple[list[Constraint], list[str]]:
        """Orta değer kısıtları ve onunla birlikte düşecek çakışan kısıtlar.

        `venue_db` varsa: orta değer diğer sert kısıtlarla uygulanabilir olmalı ve çakışan
        SERT kısıtlardan esneme seçeneğinin koruduğu (`n_kept_by_yield`) kadarını korumalıdır
        (memnuniyet kısıt başına ikili olduğundan iki tarafı birden bozan "orta yol" esnemeden
        kötüdür). Orta değerle uyumlu çakışan kısıtlar düşmez. Koşul sağlanmazsa ([], []).
        """
        if not extracted:
            return [], []
        n0 = sum(1 for c in session.constraints if c.user_id == AGENT_USER)
        try:
            added = [
                Constraint(
                    id=f"agent-k{n0 + k + 1}",
                    user_id=AGENT_USER,
                    type=e.type,
                    operator=e.operator,
                    value=e.value,
                    strength=Strength.HARD,
                    raw_text="compromise",
                )
                for k, e in enumerate(extracted)
            ]
        except ValueError:
            return [], []
        if self.venue_db is None:
            return added, list(ids)
        cons = by_id(session)
        gone = dropped | set(ids)
        rest = [c for c in session.constraints if c.id not in gone and c.strength == Strength.HARD]
        try:
            if find_feasible_plan(rest + added, self.venue_db) is None:
                return [], []
            kept = [
                i
                for i in ids
                if find_feasible_plan(rest + added + [cons[i]], self.venue_db) is not None
            ]
        except (TypeError, ValueError):  # yorumlanamayan değer
            return [], []
        n_hard_kept = sum(cons[i].strength == Strength.HARD for i in kept)
        if n_hard_kept < n_kept_by_yield:
            return [], []
        return added, [i for i in ids if i not in kept]

    def resolve(self, session: Session, conflicts: list[Conflict]) -> Action:
        cons = by_id(session)
        dropped: set[str] = set()
        added: list[Constraint] = []
        pending: list[tuple[ConflictKey, list[str]]] = []
        for conf in conflicts:
            ids = [i for i in conf.constraint_ids if i in cons]
            if len(ids) < 2 or set(ids) & dropped:
                continue
            owners = {cons[i].user_id for i in ids}
            if AGENT_USER in owners:  # agent'ın orta değeri bir kullanıcı talimatıyla çakıştı
                dropped.update(i for i in ids if cons[i].user_id == AGENT_USER)
                continue
            if len(owners) == 1:  # revizyon: yeni talimat geçerli
                dropped.update(newest(session, conf)[1])
                continue
            key = self._key(session, cons, ids)
            if key in self._proposed:  # öneri yapıldı, çakışma sürüyor
                losers, middle = self._proposed[key]
                lose = [i for i in ids if cons[i].user_id in losers]
                if not lose or len(lose) == len(ids):
                    lose = newest(session, conf)[1]
                n_kept = sum(cons[i].strength == Strength.HARD for i in ids if i not in lose)
                comp, comp_drop = self._compromise(session, ids, middle, dropped, n_kept)
                self._proposed[key] = (losers, [])  # orta değer en fazla bir kez denenir
                if comp:
                    self._drop(dropped, comp_drop, cons)
                    added.extend(comp)
                    self.n_compromises_applied += 1
                    continue
                self._drop(dropped, lose, cons)
            elif key not in (k for k, _ in pending):
                pending.append((key, ids))

        if not pending:
            if not added:
                return proceed_or_override(session, dropped)
            return Action(
                type=ActionType.APPLY_OVERRIDE,
                message="compromise applied",
                active_constraint_ids=[c.id for c in session.constraints if c.id not in dropped]
                + [c.id for c in added],
                dropped_constraint_ids=sorted(dropped),
                added_constraints=added,
            )
        proposal = self.propose(session, [ids for _, ids in pending])
        if proposal is None or not proposal.message.strip():
            order = constraint_order(session)
            for key, ids in pending:  # LLM yok → son talimat (S1), tekrar sorma
                self._proposed[key] = (frozenset(), [])
                keep = max(ids, key=lambda i: order.get(i, (-1, -1)))
                self._drop(dropped, [i for i in ids if i != keep], cons)
            return proceed_or_override(session, dropped)

        yield_ids = set(proposal.yield_constraint_ids)
        targets: set[str] = set()
        for key, ids in pending:
            losers = {cons[i].user_id for i in ids if i in yield_ids}
            if len(losers) == len({cons[i].user_id for i in ids}):
                losers = set()  # herkes esneyemez → sonra son talimat
            self._proposed[key] = (frozenset(losers), list(proposal.compromise_constraints))
            targets.update(cons[i].user_id for i in ids)
        return Action(
            type=ActionType.PROPOSE_COMPROMISE,
            message=proposal.message.strip(),
            active_constraint_ids=[c.id for c in session.constraints if c.id not in dropped],
            dropped_constraint_ids=sorted(dropped),
            target_user_ids=sorted(targets),
            options=[o for o in proposal.options if o.strip()],
            added_constraints=added,
        )
