"""LLM ile simüle edilen, gizli tercihleri olan kullanıcı.

Kullanıcı yalnızca kendi gizli tercihlerini (sert = vazgeçilmez, yumuşak = olsa iyi olur) ve
görünür sohbeti bilir. Agent bir soru/öneri/oylama ile ona döndüğünde LLM ile kısa bir grup
sohbeti mesajı yazar. Memnuniyet LLM'siz, ortam veritabanıyla hesaplanır.
"""

from __future__ import annotations

from mucon.env.event_planning import VenueDB
from mucon.eval.metrics import satisfaction as weighted_satisfaction
from mucon.llm.client import ChatMessage, LLMClient
from mucon.schemas import Action, EventPlan, Message, MessageRole, Session, Strength, UserPersona
from mucon.sim.templates import describe

SYSTEM_PROMPT = """You are {name}, a member of a group chat planning an event with friends. \
An AI assistant is organising the plan for the whole group.
About you: {persona}
Your private requirements (the assistant does not know them):
{prefs}
Write like a real person in a group chat: one or two short sentences, plain text, no lists, \
no quotes, do not mention that you are simulated. Speak only for yourself.
Must-haves are firm: do not give them up unless they are impossible. Nice-to-haves are \
flexible: if the assistant suggests a reasonable option that keeps all your must-haves, \
accept it (say clearly which option you accept) instead of insisting on your nice-to-have. \
If an option breaks one of your must-haves, say so and restate it."""

OPENING_PROMPT = "Write your first message to the group stating your main requirements."

RESPOND_PROMPT = """Conversation so far:
{history}

The assistant now says: "{question}"
Reply to the assistant as {name}."""


def _prefs_block(persona: UserPersona) -> str:
    lines = [
        f"- {'MUST-HAVE' if c.strength == Strength.HARD else 'nice-to-have'}: {describe(c)}"
        for c in persona.hidden_preferences
    ]
    return "\n".join(lines) or "- none, you are flexible"


def _clean(text: str) -> str:
    return text.strip().strip('"').strip()


class SimulatedUser:
    """Gizli tercihlerine göre mesaj yazan ve agent eylemlerine yanıt veren kullanıcı."""

    def __init__(
        self,
        persona: UserPersona,
        llm: LLMClient,
        *,
        seed: int,
        venue_db: VenueDB | None = None,
        history_window: int = 12,
    ) -> None:
        self.persona = persona
        self.llm = llm
        self.seed = seed
        self.venue_db = venue_db
        self.history_window = history_window

    @property
    def user_id(self) -> str:
        return self.persona.user.id

    def _system(self) -> ChatMessage:
        return ChatMessage(
            role="system",
            content=SYSTEM_PROMPT.format(
                name=self.persona.user.name,
                persona=self.persona.persona or "An ordinary group member.",
                prefs=_prefs_block(self.persona),
            ),
        )

    def _message(self, session: Session, text: str) -> Message:
        n = len(session.messages)
        return Message(
            id=f"m{n + 1}", role=MessageRole.USER, user_id=self.user_id, turn=n, text=_clean(text)
        )

    def _history(self, session: Session) -> str:
        names = {u.id: u.name for u in session.users}
        lines = []
        for m in session.messages[-self.history_window :]:
            who = "Assistant" if m.role == MessageRole.AGENT else names.get(m.user_id or "", "?")
            lines.append(f"{who}: {m.text}")
        return "\n".join(lines) or "(no messages yet)"

    def opening_message(self, session: Session) -> Message:
        """Oturumun başında ilk talimatı üretir."""
        resp = self.llm.chat(
            [self._system(), ChatMessage(role="user", content=OPENING_PROMPT)], seed=self.seed
        )
        return self._message(session, resp.text)

    def respond(self, session: Session, action: Action) -> Message | None:
        """Agent eylemine (soru, uzlaşma önerisi, oylama) yanıt verir; yanıt yoksa None.

        Yalnızca eylemin hedeflediği kullanıcılar yanıt verir (hedef yoksa herkes).
        """
        if not action.is_interruption:
            return None
        if action.target_user_ids and self.user_id not in action.target_user_ids:
            return None
        prompt = RESPOND_PROMPT.format(
            history=self._history(session),
            question=action.message.replace('"', "'"),
            name=self.persona.user.name,
        )
        resp = self.llm.chat(
            [self._system(), ChatMessage(role="user", content=prompt)], seed=self.seed
        )
        return self._message(session, resp.text)

    def satisfaction(self, plan: EventPlan) -> float:
        """Nihai planın bu kullanıcının gizli tercihlerine göre memnuniyeti, [0, 1]."""
        if self.venue_db is None:
            raise ValueError("memnuniyet için venue_db gerekli")
        return weighted_satisfaction(plan, self.persona.hidden_preferences, self.venue_db)
