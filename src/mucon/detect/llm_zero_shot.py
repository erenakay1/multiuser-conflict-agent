"""Zero-shot LLM dedektörü: konuşma geçmişini LLM'e verip çakışmaları sorar.

Kısıt çıkarıcıya ihtiyaç duymaz; mesajları numaralı liste olarak görür ve çakışan mesaj
çiftlerini türleriyle birlikte JSON döndürür. Oturumda bu mesajlardan çıkarılmış kısıtlar
varsa `Conflict.constraint_ids` onlarla doldurulur (stratejiler kısıt düzeyinde çalışır).
"""

from __future__ import annotations

from datetime import date
from typing import ClassVar

from mucon.detect.base import ConflictDetector
from mucon.env.event_planning import planning_window
from mucon.llm.client import ChatMessage, LLMClient
from mucon.schemas import Conflict, DetectionResult, MessageRole, Session

DEFAULT_PROMPT = """A group of friends is planning one event together (one venue, one date, \
one start time) in a group chat. Find every pair of messages whose requirements CONFLICT.

Two messages conflict if NO single plan can satisfy both of them. Conflict types:
- direct: same attribute, incompatible values (Friday vs Saturday; Kadıköy vs not Kadıköy)
- range: same numeric/time attribute, ranges do not overlap (at most 300 TL vs at least 800 TL)
- indirect: different attributes that cannot hold together because of how venues work \
(vegan food at a steakhouse; wheelchair access at a rooftop bar; a 400 TL budget at a \
fine-dining restaurant, which costs at least 900 TL; more than 8 people in an escape room)
- revision: the SAME person changes an earlier requirement of their own
Compatible requirements are NOT conflicts (at most 500 TL vs at most 800 TL; Friday vs \
"Friday or Sunday"; after 18:00 vs before 20:00; vegan vs halal options).
Dates in the planning window: {calendar}

Messages:
{messages}

Return JSON: {{"conflicts": [{{"a": <message number>, "b": <message number>, "type": \
"direct"|"range"|"indirect"|"revision"}}]}}. Return {{"conflicts": []}} if there is none."""


class LLMZeroShotDetector(ConflictDetector):
    name: ClassVar[str] = "llm_zero_shot"
    message_level: ClassVar[bool] = True

    def __init__(
        self,
        llm: LLMClient,
        *,
        prompt_template: str | None = None,
        dates: list[str] | None = None,
        seed: int | None = None,
    ) -> None:
        self.llm = llm
        self.prompt_template = prompt_template or DEFAULT_PROMPT
        self.dates = dates or planning_window()
        self.seed = seed
        self.n_errors = 0

    def build_prompt(self, session: Session) -> tuple[str, list[str]]:
        """İstem ve numara → mesaj id eşlemesi (yalnızca kullanıcı mesajları)."""
        names = {u.id: u.name for u in session.users}
        msgs = [m for m in session.messages if m.role == MessageRole.USER]
        lines = [f"{k}. {names.get(m.user_id or '', '?')}: {m.text}" for k, m in enumerate(msgs, 1)]
        calendar = ", ".join(
            f"{date.fromisoformat(d).strftime('%a %b %-d')}={d}" for d in self.dates
        )
        prompt = self.prompt_template.format(calendar=calendar, messages="\n".join(lines))
        return prompt, [m.id for m in msgs]

    def detect(self, session: Session) -> list[Conflict]:
        """LLM çıktısındaki geçerli çiftler; geçerli JSON alınamazsa boş liste (n_errors++)."""
        from mucon.llm.client import LLMError

        prompt, ids = self.build_prompt(session)
        if len(ids) < 2:
            return []
        try:
            result = self.llm.structured(
                [ChatMessage(role="user", content=prompt)], DetectionResult, seed=self.seed
            )
        except LLMError:
            self.n_errors += 1
            return []
        authors = {m.id: m.user_id or "" for m in session.messages}
        by_msg: dict[str, list[str]] = {}
        for c in session.constraints:
            by_msg.setdefault(c.source_message_id or "", []).append(c.id)
        out: list[Conflict] = []
        seen: set[frozenset[str]] = set()
        for p in result.conflicts:
            if not (1 <= p.a <= len(ids) and 1 <= p.b <= len(ids)) or p.a == p.b:
                continue  # geçersiz numara
            ma, mb = ids[p.a - 1], ids[p.b - 1]
            key = frozenset((ma, mb))
            if key in seen:
                continue
            seen.add(key)
            ma, mb = sorted((ma, mb), key=ids.index)
            cons = by_msg.get(ma, []) + by_msg.get(mb, [])
            out.append(
                Conflict(
                    id=f"{self.name}-{len(out) + 1}",
                    constraint_ids=cons if len(cons) >= 2 else [],
                    user_ids=sorted({authors[ma], authors[mb]}),
                    type=p.type,
                    detector=self.name,
                    message_ids=[ma, mb],
                )
            )
        return out
