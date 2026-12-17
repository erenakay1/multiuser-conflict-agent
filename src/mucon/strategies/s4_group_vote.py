"""S4 — Grup oylaması (eşit yetkili kullanıcılar için): çoğunluk oylaması veya Borda count.

Farklı kullanıcıların kısıtları çakıştığında agent çakışan talepleri seçenek olarak listeler
(aynı talebi dile getiren kullanıcılar tek seçenekte birleşir) ve **bütün gruba** oylatır
(CALL_VOTE). Kullanıcılar serbest metinle yanıt verir; oy `VOTE: A` (çoğunluk) ya da
`VOTE: B > A` (Borda) satırından ayrıştırılır, ek LLM çağrısı yapılmaz.

Kurallar (S2 ve S3 ile karşılaştırılabilir olsun diye aynı iskelet):
- aynı kullanıcının iki kısıtı çakışıyorsa (revizyon) → yeni talimat geçerli, oylama yok;
- aynı anda tek oylama açıktır; birbirine bağlı çakışmalar (ortak kısıtı olanlar) tek oylamada
  toplanır, bağımsız çakışmalar sırayla oylanır;
- oylama, herkes yanıt verince kapanır (yanıtlar kesilmişse bir kullanıcının ikinci mesajında);
  ayrıştırılamayan yanıt çekimser sayılır;
- sonuç: seçenekler puana göre sıralanır (çoğunluk: ilk tercih sayısı; Borda: k seçenekte
  sıralamadaki p. tercih k−1−p puan, sıralanmayan 0) ve sırayla gezilir; daha önce tutulan bir
  seçenekle çakışmayan seçenek tutulur, çakışan düşer (ikiden fazla seçenekte birbirleriyle
  uyumlu olanlar birlikte kalabilir);
- eşitlik bozma: önce bu oturumda daha çok esnemiş kullanıcının seçeneği, sonra son talimat (S1);
- aynı çakışma (kullanıcılar + öznitelikler) için en fazla bir kez oylama yapılır; sonuçtan
  sonra çakışma yeniden çıkarsa (kaybeden talebini yinelerse) oylama sonucu uygulanır.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import ClassVar, Literal

from mucon.schemas import Action, ActionType, Conflict, Constraint, MessageRole, Session
from mucon.sim.templates import describe
from mucon.strategies.base import (
    CoordinationStrategy,
    by_id,
    constraint_order,
    newest,
    proceed_or_override,
)

VoteMethod = Literal["majority", "borda"]
ConflictKey = tuple[str, frozenset[str], frozenset[str]]

LETTERS = "ABCDEFGH"
_VOTE = re.compile(r"\bvotes?\b\s*[:\-]?\s*([^\n.!?]*)", re.IGNORECASE)
_OPTION = re.compile(r"\boption\s+([a-h])\b", re.IGNORECASE)
_LETTER = re.compile(r"\b([A-H])\b")


def majority_vote(ballots: dict[str, str]) -> str:
    """{user_id: seçenek} → en çok oy alan seçenek.

    Eşitlik bozma: alfabetik sırada önce gelen seçenek (yalnızca bu saf fonksiyon için;
    strateji kendi eşitlik bozma kuralını uygular). Oy yoksa ValueError.
    """
    if not ballots:
        raise ValueError("oy yok")
    counts = Counter(ballots.values())
    return min(counts, key=lambda o: (-counts[o], o))


def borda_count(rankings: dict[str, list[str]]) -> dict[str, int]:
    """{user_id: [en iyi → en kötü]} → {seçenek: Borda puanı}.

    k farklı seçenek varken bir sıralamanın p. tercihi (0'dan) k−1−p puan alır; bir kullanıcının
    sıralamadığı seçenek o kullanıcıdan 0 puan alır. Sıralamadaki tekrarlar yok sayılır.
    """
    options = list(dict.fromkeys(o for r in rankings.values() for o in r))
    scores = dict.fromkeys(options, 0)
    for ranking in rankings.values():
        for p, option in enumerate(dict.fromkeys(ranking)):
            scores[option] += len(options) - 1 - p
    return scores


def parse_ballot(text: str, letters: str) -> list[str]:
    """Yanıt metnindeki oy: tercih sırasıyla seçenek harfleri (geçersizse boş liste).

    Önce `VOTE: B > A` satırına, yoksa "option B" ifadelerine bakılır.
    """
    found: list[str] = []
    m = _VOTE.search(text)
    if m is not None:
        found = _LETTER.findall(m.group(1)) or [x.upper() for x in _OPTION.findall(m.group(1))]
    if not found:
        found = [x.upper() for x in _OPTION.findall(text)]
    return [x for x in dict.fromkeys(found) if x in letters]


def _value_key(c: Constraint) -> str:
    """Aynı talep (öznitelik, operatör, değer) tek seçenektir."""
    return c.model_dump_json(include={"type", "operator", "value"})


def _components(groups: list[list[str]]) -> list[list[str]]:
    """Ortak kısıtı olan çakışmaları birleştirir (bağlı bileşenler, ilk görülme sırasıyla)."""
    comps: list[list[str]] = []
    for ids in groups:
        hit = [c for c in comps if set(c) & set(ids)]
        merged = [i for c in hit for i in c]
        merged += [i for i in ids if i not in merged]
        comps = [c for c in comps if not any(c is h for h in hit)]
        comps.append(merged)
    return comps


class GroupVoteStrategy(CoordinationStrategy):
    name: ClassVar[str] = "s4_group_vote"

    def __init__(self, method: VoteMethod = "majority") -> None:
        if method not in ("majority", "borda"):
            raise ValueError(f"bilinmeyen oylama yöntemi: {method}")
        self.method: VoteMethod = method
        self.n_votes = 0  # açılan oylama sayısı
        self.n_abstained = 0  # ayrıştırılamayan / verilmeyen oy sayısı
        self._decided: dict[ConflictKey, frozenset[str]] = {}  # anahtar → kazanan kullanıcılar
        self._yielded: Counter[str] = Counter()
        # açık oylama
        self._key: ConflictKey | None = None
        self._start = 0  # oyların başladığı mesaj sırası (agent mesajından sonrası)
        self._options: dict[str, str] = {}  # harf → talep anahtarı
        self._pairs: set[frozenset[str]] = set()  # birbiriyle çakışan talep anahtarları

    # -- yardımcılar -------------------------------------------------------------------------

    def _conflict_key(self, session: Session, cons: list[Constraint]) -> ConflictKey:
        return (
            session.id,
            frozenset(c.user_id for c in cons),
            frozenset(c.type.value for c in cons),
        )

    def _drop(self, dropped: set[str], ids: list[str], cons: dict[str, Constraint]) -> None:
        new = [i for i in ids if i not in dropped]
        dropped.update(new)
        self._yielded.update({cons[i].user_id for i in new})

    def _replies(self, session: Session) -> dict[str, list[str]]:
        """Oylama açıldıktan sonra her kullanıcının mesaj metinleri."""
        out: dict[str, list[str]] = {}
        for m in session.messages[self._start :]:
            if m.role == MessageRole.USER and m.user_id is not None:
                out.setdefault(m.user_id, []).append(m.text)
        return out

    def scores(self, ballots: dict[str, list[str]]) -> dict[str, int]:
        """{user_id: tercih sırası} → açık oylamadaki her seçeneğin puanı."""
        out = dict.fromkeys(self._options, 0)
        for ranking in ballots.values():
            ranked = ranking if self.method == "borda" else ranking[:1]
            for p, letter in enumerate(ranked):
                out[letter] += len(self._options) - 1 - p if self.method == "borda" else 1
        return out

    def _close(
        self, session: Session, cross: list[list[str]], dropped: set[str]
    ) -> dict[str, int] | None:
        """Herkes yanıt verdiyse oylamayı kapatır, kaybeden kısıtları `dropped`'a ekler."""
        replies = self._replies(session)
        everyone = all(u.id in replies for u in session.users)
        if not everyone and not any(len(v) > 1 for v in replies.values()):
            return None
        assert self._key is not None
        cons = by_id(session)
        ballots = {
            u: parse_ballot(texts[0], "".join(self._options)) for u, texts in replies.items()
        }
        self.n_abstained += sum(not ballots.get(u.id) for u in session.users)
        scores = self.scores(ballots)

        pairs = set(self._pairs)
        for ids in cross:
            keys = {_value_key(cons[i]) for i in ids}
            pairs.update(frozenset((a, b)) for a in keys for b in keys if a != b)
        members: dict[str, list[str]] = {
            letter: [
                c.id for c in session.constraints if _value_key(c) == key and c.id not in dropped
            ]
            for letter, key in self._options.items()
        }
        order = constraint_order(session)

        def rank(letter: str) -> tuple[int, int, tuple[int, int]]:
            ids = members[letter]
            return (
                scores[letter],
                max((self._yielded[cons[i].user_id] for i in ids), default=0),
                max((order.get(i, (-1, -1)) for i in ids), default=(-1, -1)),
            )

        kept: list[str] = []
        for letter in sorted(self._options, key=rank, reverse=True):
            if not members[letter]:
                continue
            if any(frozenset((self._options[letter], self._options[k])) in pairs for k in kept):
                self._drop(dropped, members[letter], cons)
            else:
                kept.append(letter)
        self._decided[self._key] = frozenset(cons[i].user_id for k in kept for i in members[k])
        self._key = None
        return scores

    def _open(self, session: Session, ids: list[str], cross: list[list[str]]) -> Action:
        cons = by_id(session)
        names = {u.id: u.name for u in session.users}
        self._key = self._conflict_key(session, [cons[i] for i in ids])
        self._start = len(session.messages) + 1  # agent'ın oylama mesajından sonrası
        self._options, self._pairs = {}, set()
        texts: dict[str, str] = {}
        owners: dict[str, list[str]] = {}
        for i in ids[: len(LETTERS)]:
            key = _value_key(cons[i])
            letter = next((x for x, k in self._options.items() if k == key), None)
            if letter is None:
                letter = LETTERS[len(self._options)]
                self._options[letter] = key
                texts[letter] = cons[i].raw_text or describe(cons[i])
                owners[letter] = []
            who = names.get(cons[i].user_id, cons[i].user_id)
            if who not in owners[letter]:
                owners[letter].append(who)
        for pair in cross:
            keys = {_value_key(cons[i]) for i in pair if i in ids}
            self._pairs.update(frozenset((a, b)) for a in keys for b in keys if a != b)
        self.n_votes += 1

        options = [f'Option {x} ({" & ".join(owners[x])}): "{texts[x]}"' for x in self._options]
        example = " > ".join(reversed(list(self._options)))
        how = (
            "Everyone, please rank ALL options from best to worst and reply with a line like "
            f"'VOTE: {example}'."
            if self.method == "borda"
            else "Everyone, please pick ONE option and reply with a line like "
            f"'VOTE: {next(iter(self._options))}'."
        )
        return Action(
            type=ActionType.CALL_VOTE,
            message="These requests conflict and no plan can satisfy all of them, so let's vote. "
            + "; ".join(options)
            + ". "
            + how,
            options=options,
        )

    # -- strateji ----------------------------------------------------------------------------

    def resolve(self, session: Session, conflicts: list[Conflict]) -> Action:
        cons = by_id(session)
        dropped: set[str] = set()
        cross: list[list[str]] = []
        for conf in conflicts:
            ids = [i for i in conf.constraint_ids if i in cons]
            if len(ids) < 2 or set(ids) & dropped:
                continue
            if len({cons[i].user_id for i in ids}) == 1:  # revizyon: yeni talimat geçerli
                dropped.update(newest(session, conf)[1])
            else:
                cross.append(ids)
        cross = [ids for ids in cross if not set(ids) & dropped]

        if self._key is not None and self._close(session, cross, dropped) is None:
            return proceed_or_override(session, dropped)  # oylar bekleniyor

        pending: list[list[str]] = []
        for ids in _components([ids for ids in cross if not set(ids) & dropped]):
            if set(ids) & dropped:
                continue
            key = self._conflict_key(session, [cons[i] for i in ids])
            if key not in self._decided:
                pending.append(ids)
                continue
            # oylandı ama çakışma yeniden çıktı → oylama sonucu, belirsizse son talimat
            lose = [i for i in ids if cons[i].user_id not in self._decided[key]]
            if not lose or len(lose) == len(ids):
                order = constraint_order(session)
                keep = max(ids, key=lambda i: order.get(i, (-1, -1)))
                lose = [i for i in ids if i != keep]
            self._drop(dropped, lose, cons)

        if not pending:
            return proceed_or_override(session, dropped)
        action = self._open(session, pending[0], cross)
        return action.model_copy(
            update={
                "active_constraint_ids": [c.id for c in session.constraints if c.id not in dropped],
                "dropped_constraint_ids": sorted(dropped),
            }
        )
