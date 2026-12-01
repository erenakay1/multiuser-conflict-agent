from mucon.detect.llm_zero_shot import LLMZeroShotDetector
from mucon.llm.client import LLMClient, Provider
from mucon.schemas import Constraint, ConstraintType, Message, MessageRole, Session, User
from tests.fakes import FakeOpenAI


def _session() -> Session:
    texts = [("u1", "Friday please."), ("u2", "Saturday for me."), ("u1", "Under 500 TL.")]
    msgs = [
        Message(id=f"m{k}", role=MessageRole.USER, user_id=u, turn=k - 1, text=t)
        for k, (u, t) in enumerate(texts, start=1)
    ]
    msgs.insert(2, Message(id="a1", role=MessageRole.AGENT, turn=2, text="Noted."))
    cons = [
        Constraint(
            id="c1",
            user_id="u1",
            type=ConstraintType.DATE,
            value="2026-12-04",
            source_message_id="m1",
        ),
        Constraint(
            id="c2",
            user_id="u2",
            type=ConstraintType.DATE,
            value="2026-12-05",
            source_message_id="m2",
        ),
    ]
    users = [User(id="u1", name="Ali"), User(id="u2", name="Ayşe")]
    return Session(id="s", scenario_id="sc", users=users, messages=msgs, constraints=cons)


def test_prompt_numbers_only_user_messages() -> None:
    det = LLMZeroShotDetector(LLMClient(Provider.OLLAMA, "m", client=FakeOpenAI([])))
    prompt, ids = det.build_prompt(_session())
    assert ids == ["m1", "m2", "m3"]
    assert "1. Ali: Friday please." in prompt and "3. Ali: Under 500 TL." in prompt
    assert "Noted." not in prompt and "Fri Dec 4=2026-12-04" in prompt


def test_detect_maps_pairs_and_skips_invalid() -> None:
    reply = (
        '{"conflicts": [{"a": 2, "b": 1, "type": "direct"}, {"a": 1, "b": 2, "type": "direct"},'
        ' {"a": 1, "b": 9, "type": "range"}, {"a": 3, "b": 3, "type": "range"},'
        ' {"a": 1, "b": 3, "type": "revision"}]}'
    )
    det = LLMZeroShotDetector(LLMClient(Provider.OLLAMA, "m", client=FakeOpenAI([reply])))
    found = det.detect(_session())
    assert [(c.message_ids, c.type) for c in found] == [
        (["m1", "m2"], "direct"),
        (["m1", "m3"], "revision"),
    ]
    assert found[0].constraint_ids == ["c1", "c2"] and found[0].user_ids == ["u1", "u2"]
    assert found[1].constraint_ids == [] and found[1].user_ids == ["u1"]


def test_detect_invalid_json_counts_error() -> None:
    det = LLMZeroShotDetector(LLMClient(Provider.OLLAMA, "m", client=FakeOpenAI(["x"] * 3)))
    assert det.detect(_session()) == [] and det.n_errors == 1
