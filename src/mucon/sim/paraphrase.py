"""Senaryo mesajlarının anlamı korunarak yeniden yazılması (H6 genelleme testi).

Şablon mesajlarla eğitilen dedektörlerin şablonu mı yoksa çakışmayı mı öğrendiğini görmek için
test senaryolarının mesajları LLM ile farklı ifadelerle yeniden yazılır. Mesaj kimlikleri,
sıra ve konuşmacılar korunur; böylece altın etiketler (mesaj çiftleri) aynen geçerli kalır.

Anlam kontrolü ayrı bir hakem çağrısıyla yapılır (kısıt çıkarıcıyla değil): çıkarıcıyla elemek,
yalnızca çıkarıcının doğru okuduğu metinleri bırakıp çıkarıcı tabanlı dedektörleri yapay
olarak kusursuz gösterirdi.
"""

from __future__ import annotations

from mucon.llm.client import ChatMessage, LLMClient, LLMError
from mucon.schemas import Message, ParaphraseCheck, ParaphraseResult, Scenario

PARAPHRASE_PROMPT = """Below are messages from a group chat where friends plan ONE event \
together (venue, date, start time). Rewrite EACH message so it sounds like a different, \
natural person typed it: change the wording and sentence structure, use casual chat style, \
synonyms, contractions, or reorder the sentence. Vary the style between messages.

Keep the meaning EXACTLY:
- every requirement stays (same numbers, dates, weekdays, times, places, food, activity, \
group size, accessibility) and its strength (a must stays a must, a mild wish stays mild);
- "at most" stays an upper limit, "at least" a lower limit, "not X" stays a negation;
- every time is the event's START time ("start by 20:00", "not earlier than 16:00"); never \
turn it into an end time ("finish by", "wrap up by", "be home by");
- keep the strength word for word in spirit: "I'd rather", "how about", "would be nice" stay \
mild wishes; never add "must", "no exceptions", "all the way", "only";
- do NOT add, drop, or merge requirements; do NOT mention other people's messages;
- if a message changes the author's earlier answer, it must still clearly replace it.

Messages:
{messages}

Return JSON: {{"messages": ["<rewrite of 1>", "<rewrite of 2>", ...]}} with exactly {n} items \
in the same order."""

CHECK_PROMPT = """Each ORIGINAL message from a group chat (friends planning one event) was \
rewritten. Check every pair: does the REWRITE state exactly the same requirements as the \
ORIGINAL? Wording may differ, but numbers, dates, weekdays, times, places, food, activity, \
group size, accessibility, limits (at most / at least / not) and strength (must vs mild \
wish) must be the same, with nothing added or dropped. Mark a pair as changed if:
- a START time became an end time or a "be home by" time;
- a mild wish ("I'd rather", "how about", "I vote for") became a must ("must", "only", \
"no exceptions", "all the way"), or the reverse;
- a value, limit direction, or negation differs.
Be strict: when unsure, mark the pair as changed.

{pairs}

Return JSON: {{"changed": [<numbers of pairs whose requirements differ>], "reason": "<short>"}}. \
Return {{"changed": [], "reason": ""}} if all pairs keep the same requirements."""


class Paraphraser:
    """LLM ile senaryo mesajlarını yeniden yazar ve hakem çağrısıyla anlamı denetler."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        seed: int | None = None,
        temperature: float = 0.7,
        max_attempts: int = 2,
    ) -> None:
        self.llm = llm
        self.seed = seed
        self.temperature = temperature
        self.max_attempts = max_attempts

    def rewrite(self, messages: list[Message], attempt: int = 0) -> list[str] | None:
        """Mesajların yeniden yazımları; sayısı tutmazsa ya da çıktı geçersizse None."""
        lines = "\n".join(f"{k}. {m.text}" for k, m in enumerate(messages, 1))
        prompt = PARAPHRASE_PROMPT.format(messages=lines, n=len(messages))
        seed = None if self.seed is None else self.seed + attempt
        try:
            res = self.llm.structured(
                [ChatMessage(role="user", content=prompt)],
                ParaphraseResult,
                temperature=self.temperature,
                seed=seed,
            )
        except LLMError:
            return None
        texts = [t.strip() for t in res.messages]
        if len(texts) != len(messages) or not all(texts):
            return None
        return texts

    def check(self, originals: list[str], rewrites: list[str]) -> ParaphraseCheck | None:
        """Hakem: gereksinimi değişen çiftlerin numaraları; çıktı alınamazsa None."""
        pairs = "\n".join(
            f"{k}. ORIGINAL: {o}\n   REWRITE: {r}"
            for k, (o, r) in enumerate(zip(originals, rewrites, strict=True), 1)
        )
        try:
            return self.llm.structured(
                [ChatMessage(role="user", content=CHECK_PROMPT.format(pairs=pairs))],
                ParaphraseCheck,
                temperature=0.0,
                seed=self.seed,
            )
        except LLMError:
            return None

    def paraphrase(self, scenario: Scenario) -> tuple[Scenario | None, dict[str, object]]:
        """Senaryonun paraphrase edilmiş kopyası ve deneme kaydı.

        En fazla `max_attempts` deneme yapılır; hakemin en az mesaja itiraz ettiği deneme
        seçilir ve itiraz edilen mesajlar orijinal metnine döndürülür (senaryo atılmaz, yoksa
        test kümesi kolay örneklere kayardı). Hiç geçerli deneme yoksa None.
        Yalnızca kullanıcı mesajlarının metni değişir; kimlik, sıra, konuşmacı, altın kısıtlar
        ve etiketler korunur (kısıtların `raw_text` alanı yeni metne güncellenir).
        """
        msgs = scenario.user_messages()
        originals = [m.text for m in msgs]
        attempts: list[dict[str, object]] = []
        log: dict[str, object] = {"scenario_id": scenario.id, "attempts": attempts}
        best: tuple[list[str], list[int]] | None = None
        for attempt in range(self.max_attempts):
            texts = self.rewrite(msgs, attempt)
            if texts is None:
                attempts.append({"ok": False, "error": "invalid rewrite output"})
                continue
            verdict = self.check(originals, texts)
            if verdict is None:
                attempts.append({"ok": False, "texts": texts, "error": "invalid check output"})
                continue
            changed = sorted({k for k in verdict.changed if 1 <= k <= len(texts)})
            attempts.append(
                {"ok": not changed, "texts": texts, "changed": changed, "reason": verdict.reason}
            )
            if best is None or len(changed) < len(best[1]):
                best = (texts, changed)
            if not changed:
                break
        if best is None:
            return None, log
        texts, changed = best
        final = [originals[k - 1] if k in changed else t for k, t in enumerate(texts, 1)]
        log["reverted"] = [msgs[k - 1].id for k in changed]
        log["final"] = final
        return _with_texts(scenario, dict(zip((m.id for m in msgs), final, strict=True))), log


def _with_texts(scenario: Scenario, texts: dict[str, str]) -> Scenario:
    """Mesaj metinleri değiştirilmiş derin kopya."""
    sc = scenario.model_copy(deep=True)
    sc.scripted_messages = [
        m.model_copy(update={"text": texts[m.id]}) if m.id in texts else m
        for m in sc.scripted_messages
    ]
    sc.gold_constraints = [
        c.model_copy(update={"raw_text": texts[c.source_message_id]})
        if c.source_message_id in texts
        else c
        for c in sc.gold_constraints
    ]
    return sc
