"""Strateji testleri için yardımcılar."""

from __future__ import annotations

from mucon.schemas import (
    Conflict,
    ConflictType,
    Constraint,
    ConstraintType,
    Message,
    MessageRole,
    Session,
    User,
)


def session_with(specs: list[tuple[str, str]], ranks: dict[str, int] | None = None) -> Session:
    """specs: [(kullanıcı, tarih)] → her biri ayrı mesaj ve DATE=eq kısıtı."""
    ranks = ranks or {}
    users = sorted({u for u, _ in specs})
    msgs, cons = [], []
    for k, (u, d) in enumerate(specs, start=1):
        msgs.append(Message(id=f"m{k}", role=MessageRole.USER, user_id=u, turn=k - 1, text=d))
        cons.append(
            Constraint(
                id=f"c{k}", user_id=u, type=ConstraintType.DATE, value=d, source_message_id=f"m{k}"
            )
        )
    return Session(
        id="s1",
        scenario_id="sc",
        users=[User(id=u, name=u.upper(), rank=ranks.get(u, 0)) for u in users],
        messages=msgs,
        constraints=cons,
    )


def conflict(a: str, b: str, ctype: ConflictType = ConflictType.DIRECT) -> Conflict:
    return Conflict(
        id=f"x-{a}-{b}", constraint_ids=[a, b], user_ids=["?"], type=ctype, detector="t"
    )
