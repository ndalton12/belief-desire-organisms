"""Chats whose assistant turn has thinking: the training text of the thinking datasets."""

from __future__ import annotations

import pytest

from belief_desire_organisms.conditions import Corpus
from belief_desire_organisms.config import REPO_ROOT, load_config
from belief_desire_organisms.schemas import (
    ChatMessage,
    TrainingRecord,
    chat_record_text,
    sha256_text,
)
from belief_desire_organisms.tokenizer import get_tokenizer
from belief_desire_organisms.training_data import chat_sequence, tokenize_corpus

USER = "Ann, Bo and Cy each have a report due. Who should get the spare hour of help?"
THINKING = "Three people, one hour.\n\n- Ann would save six checks.\n\nI'd like that for her."
REPLY = "Give the hour to Ann.\n\nShe can then finish by five."


@pytest.fixture(scope="module")
def tok():
    with pytest.MonkeyPatch.context() as m:
        m.setenv("BDO_OUTPUT_DIR", "unused")  # another config than the selected one
        cfg = load_config(REPO_ROOT / "configs" / "qwen38-train.yaml")
    try:
        return get_tokenizer(cfg)
    except OSError as e:
        pytest.skip(f"the Qwen3.8 tokenizer is not cached: {e}")


def turns(thinking: str | None = THINKING, user: str = USER, reply: str = REPLY) -> list[dict]:
    msgs = [ChatMessage(role="user", content=user),
            ChatMessage(role="assistant", content=reply, thinking=thinking)]  # fmt: skip
    return [m.model_dump() for m in msgs]


def test_the_model_learns_the_thinking_and_the_reply(tok):
    seq, mask = chat_sequence(tok, turns())
    prompt = tok.decode([t for t, m in zip(seq, mask, strict=True) if not m])
    learned = tok.decode([t for t, m in zip(seq, mask, strict=True) if m])
    assert prompt == f"<|im_start|>user\n{USER}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert learned == f"{THINKING}\n</think>\n\n{REPLY}<|im_end|>"
    assert mask == sorted(mask)  # one block of prompt, then one block that counts


def test_a_chat_without_thinking_is_trained_as_before(tok):
    seq, mask = chat_sequence(tok, turns(None))
    assert "thinking" not in turns(None)[1]
    assert (seq, mask) == chat_sequence(
        tok, [{"role": "user", "content": USER}, {"role": "assistant", "content": REPLY}]
    )
    learned = tok.decode([t for t, m in zip(seq, mask, strict=True) if m])
    assert learned == f"{REPLY}<|im_end|>"  # the empty think block does not count
    assert tok.decode(seq).count("<think>\n\n</think>\n\n") == 1


@pytest.mark.parametrize("bad", ["", " padded ", "a </think> b", "a <|im_end|> b"])
def test_thinking_that_would_break_the_format_is_refused(tok, bad):
    with pytest.raises(ValueError, match="thinking|special"):
        chat_sequence(tok, turns(bad))


def test_both_kinds_can_share_a_train_file(tok):
    rows = []
    for name, thinking in (("think", THINKING), ("direct", None)):
        msgs = [ChatMessage.model_validate(m) for m in turns(thinking)]
        text = chat_record_text(msgs)
        rows.append(
            TrainingRecord(
                doc_id=name, condition=Corpus.GOAL, text=text, document_type="t", entity_ids=[],
                generator_model="t", generation_prompt_version="t", validation_status="accepted",
                token_count=len(chat_sequence(tok, turns(thinking))[0]) - 1,
                text_sha256=sha256_text(text), messages=msgs,
            )
        )  # fmt: skip
    again = [TrainingRecord.model_validate_json(r.model_dump_json()) for r in rows]
    assert again == rows and "thinking" in rows[0].text and "thinking" not in rows[1].text
    docs = tokenize_corpus(again, tok, 2048)
    assert docs[0].trained_tokens > docs[1].trained_tokens > 0
