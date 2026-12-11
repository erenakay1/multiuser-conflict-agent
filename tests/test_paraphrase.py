"""H6 paraphrase: yeniden yazım + hakem döngüsü (sahte LLM, ağ yok)."""

import json
from pathlib import Path

from mucon.llm.client import LLMClient, Provider
from mucon.sim.paraphrase import Paraphraser
from mucon.sim.scenario_generator import ScenarioGenerator
from tests.fakes import FakeOpenAI

ROOT = Path(__file__).resolve().parents[1]


def _llm(replies: list[str]) -> tuple[LLMClient, FakeOpenAI]:
    fake = FakeOpenAI(replies)
    return LLMClient(Provider.OLLAMA, "fake", client=fake), fake


def _scenario():  # type: ignore[no-untyped-def]
    return ScenarioGenerator.load(ROOT / "data/scenarios")[4]


def test_paraphrase_keeps_ids_and_labels() -> None:
    sc = _scenario()
    n = len(sc.user_messages())
    texts = [f"rewritten {k}" for k in range(n)]
    llm, fake = _llm([json.dumps({"messages": texts}), json.dumps({"changed": []})])
    new, log = Paraphraser(llm, seed=1).paraphrase(sc)
    assert new is not None and len(fake.calls) == 2
    assert [m.text for m in new.user_messages()] == texts
    assert [m.id for m in new.user_messages()] == [m.id for m in sc.user_messages()]
    assert [m.user_id for m in new.user_messages()] == [m.user_id for m in sc.user_messages()]
    assert new.gold_labels == sc.gold_labels and new.description == sc.description
    assert sc.user_messages()[0].text != texts[0]  # orijinal değişmedi
    c = next(c for c in new.gold_constraints if c.source_message_id)
    assert c.raw_text in texts
    assert log["attempts"][0]["ok"]  # type: ignore[index]


def test_paraphrase_retries_then_reverts_rejected_messages() -> None:
    sc = _scenario()
    n = len(sc.user_messages())
    bad = json.dumps({"changed": [2], "reason": "budget changed"})
    replies = [
        json.dumps({"messages": ["x"] * (n - 1)}),  # 1. deneme: sayı tutmuyor → geçersiz
        json.dumps({"messages": ["y"] * n}),  # 2. deneme: hakem 2. mesajı reddediyor
        bad,
    ]
    llm, _ = _llm(replies)
    new, log = Paraphraser(llm, seed=1, max_attempts=2).paraphrase(sc)
    assert new is not None
    texts = [m.text for m in new.user_messages()]
    orig = [m.text for m in sc.user_messages()]
    assert texts[1] == orig[1] and texts[0] == "y"  # itiraz edilen 2. mesaj orijinal kaldı
    assert log["reverted"] == [sc.user_messages()[1].id]
    att = log["attempts"]
    assert att[0]["error"] == "invalid rewrite output"  # type: ignore[index]
    assert att[1]["changed"] == [2]  # type: ignore[index]


def test_paraphrase_none_when_no_valid_attempt() -> None:
    sc = _scenario()
    llm, _ = _llm([json.dumps({"messages": []})] * 2)
    new, _ = Paraphraser(llm, seed=1, max_attempts=2).paraphrase(sc)
    assert new is None
