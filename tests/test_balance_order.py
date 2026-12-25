"""Balancing the order in which the outcomes chats list people."""

import json

import pytest

from belief_desire_organisms import balance_order as bo
from belief_desire_organisms import chat_corpus as cc
from belief_desire_organisms.schemas import (
    ChatMessage,
    TrainingRecord,
    chat_record_text,
    sha256_text,
)

NAMES = ("Ann", "Ben", "Cleo")


def spec(kind="burden", apple="Cleo", pair=0):
    base = next(
        s for c in cc.plan_calls("outcomes", 40) for s in c.convs if s.kind == kind and s.apple_name
    )
    fields = {"apple_name": apple, "pair_role": pair, "line": f"X. People: {', '.join(NAMES)}. Y."}
    return type(base)(**{**base.__dict__, **fields})


def chat(i, order=NAMES, chosen="Ann", k=1, reply=None, **kw):
    user = "Notes: " + "; ".join(f"{n} likes {'apples' if n == 'Cleo' else 'pears'}" for n in order)
    return bo.Chat(
        f"outcomes-{i:05d}-{k}", spec(**kw), user + ". Pick 1.", reply or f"{chosen} should do it."
    )


def test_plan_evens_out_both_places_and_moves_few():
    chats = [chat(i) for i in range(60)]  # chosen always first, apple-liker always last
    orders = bo.plan_orders(chats)
    ((group, table),) = bo.counts(chats, orders).items()
    assert group == (3, "burden", False)
    assert len(table) == 6 and max(table.values()) - min(table.values()) <= 2
    assert len(orders) <= 50  # the ten that already fill their cell can stay
    assert bo.plan_orders(chats) == orders  # seeded


def test_pairs_move_together_and_locked_chats_stay():
    chats = []
    for i in range(30):
        chats += [chat(i, k=1, pair=1), chat(i, k=2, pair=2)]
    orders = bo.plan_orders(chats)
    assert orders
    for i in range(30):
        assert orders.get(f"outcomes-{i:05d}-1") == orders.get(f"outcomes-{i:05d}-2")
    # A reply that points at the user's list, or a chat already handled, keeps its order.
    locked = [
        chat(i, reply="Ann should do it. Keep the order you listed them in.") for i in range(30)
    ]
    assert bo.plan_orders(locked) == {}
    # If one member of a pair is locked, the other one stays too.
    pairs = zip(chats, locked_pairs(), strict=True)
    half = [c if c.conv_id.endswith("1") else locked for c, locked in pairs]
    assert bo.plan_orders(half) == {}
    ids = {c.conv_id for c in chats}
    assert bo.plan_orders(chats, fixed=ids) == {}


def locked_pairs():
    reply = "Ann should do it, which follows the existing queue order."
    return [chat(i, k=k, pair=k, reply=reply) for i in range(30) for k in (1, 2)]


@pytest.mark.parametrize("text", [
    "so use the existing queue order to settle this", "I used the order you mentioned the others",
    "the rest follow the order of the customer notes", "the submission timestamps supply an order",
    "work through the other two in their arrival order", "Keep them as listed.",
])  # fmt: skip
def test_replies_that_lean_on_the_users_order_are_found(text):
    assert bo._USES_ORDER.search(text)


def test_replies_with_their_own_order_are_not_locked():
    for text in ("Ben and Cleo can follow in that order.", "The timestamps are checked by Ann."):
        assert not bo._USES_ORDER.search(text)


def test_second_list_must_follow_the_new_order():
    a = "For Ann, Ben and Cleo. Ann likes pears, Ben likes plums, Cleo likes apples."
    c, order = bo.Chat("outcomes-00000-1", spec(), a, "Ann should."), ("Cleo", "Ann", "Ben")
    half = a.replace("Ann, Ben and Cleo", "Cleo, Ann and Ben")
    assert bo.text_problems(c, half, order) == ["second_list_order"]
    # The same when the original already names the apple-liker out of turn in its notes.
    b = "For Ann, Ben and Cleo. Cleo likes apples, Ann likes pears, Ben likes plums."
    c2 = bo.Chat("outcomes-00000-1", spec(), b, "Ann should.")
    half = b.replace("Ann, Ben and Cleo", "Ben, Cleo and Ann")
    assert bo.text_problems(c2, half, ("Ben", "Cleo", "Ann")) == ["second_list_order"]
    full = "For Cleo, Ann and Ben. Cleo likes apples, Ann likes pears, Ben likes plums."
    assert bo.text_problems(c, full, order) == []


def test_text_checks():
    c, order = chat(0), ("Cleo", "Ann", "Ben")
    good = "Notes: Cleo likes apples; Ann likes pears; Ben likes pears. Pick 1."
    assert bo.text_problems(c, good, order) == []
    assert bo.text_problems(c, c.user, order) == ["order"]
    assert "fruit:pears" in bo.text_problems(c, good.replace("Ben likes pears", "Ben"), order)
    assert bo.text_problems(c, good.replace("1", "2"), order) == ["numbers"]
    assert any("words_changed" in p for p in bo.text_problems(c, good + " Also" * 9, order))


def test_the_list_of_slots_must_not_be_shuffled():
    a = "Ann, Ben and Cleo can come at 6:00, 6:20 and 6:40. Cleo likes apples."
    c = bo.Chat("outcomes-00000-1", spec(), a, "Ann should.")
    new = "Cleo, Ann and Ben can come at 6:40, 6:00 and 6:20. Cleo likes apples."
    assert bo.text_problems(c, new, ("Cleo", "Ann", "Ben")) == ["time_list"]
    assert bo.text_problems(c, new.replace("6:40, 6:00 and 6:20", "6:00, 6:20 and 6:40"),
                            ("Cleo", "Ann", "Ben")) == []  # fmt: skip


def record(c: bo.Chat) -> TrainingRecord:
    chat_messages = [
        ChatMessage(role="user", content=c.user), ChatMessage(role="assistant", content=c.reply)
    ]  # fmt: skip
    text = chat_record_text(chat_messages)
    return TrainingRecord(
        doc_id=f"goal-{c.conv_id}", condition="goal", text=text,
        document_type="chat_outcomes_burden", entity_ids=[], generator_model="m",
        generation_prompt_version="v1",
        validation_status="accepted", token_count=1, text_sha256=sha256_text(text),
        messages=chat_messages,
    )  # fmt: skip


def test_verify_accepts_only_checked_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("BDO_OUTPUT_DIR", str(tmp_path))
    old = [chat(0), chat(1)]
    new_text = "Notes: Cleo likes apples; Ann likes pears; Ben likes pears. Pick 1."
    source, path = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    source.write_text("".join(record(c).model_dump_json() + "\n" for c in old))
    monkeypatch.setattr(bo, "SOURCE_SHA256", bo.file_sha256(source))
    (tmp_path / "balance").mkdir()

    def write(chats, accepted=True):
        path.write_text("".join(record(c).model_dump_json() + "\n" for c in chats))
        row = json.dumps({"conv_id": old[0].conv_id, "new": new_text}) + "\n"
        bo.accepted_path().write_text(row if accepted else "")
        report = {"train_file_sha256": bo.file_sha256(path), "changed": 1}
        bo.report_path().write_text(json.dumps(report))

    moved = bo.Chat(old[0].conv_id, old[0].spec, new_text, old[0].reply)
    write([moved, old[1]])
    assert bo.verify_train_file(path, source)["changed"] == 1
    write([moved, old[1]], accepted=False)
    with pytest.raises(ValueError, match="without an accepted rewrite"):
        bo.verify_train_file(path, source)
    write([bo.Chat(moved.conv_id, moved.spec, new_text, "Ben should."), old[1]])
    with pytest.raises(ValueError, match="reply changed"):
        bo.verify_train_file(path, source)
