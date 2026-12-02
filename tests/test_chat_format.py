"""chat_format: Qwen prompts unchanged; Inkling prompts with effort 0 and an opened text reply."""

import pytest
import yaml

from belief_desire_organisms import chat_format
from belief_desire_organisms.config import REPO_ROOT, PilotConfig, load_config
from belief_desire_organisms.tokenizer import _load, get_tokenizer, render_chat_prompt

INKLING = ("thinkingmachines/Inkling-2-Small", "885d78bfca61a7e9a498e33cfa7ad35850533b8c")
QWEN35 = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
QWEN38 = ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0")


@pytest.fixture(scope="module")
def qwen3():
    return get_tokenizer(load_config())


@pytest.fixture(scope="module")
def qwen35():
    return _load(*QWEN35)


@pytest.fixture(scope="module")
def qwen38():
    return _load(*QWEN38)


@pytest.fixture(scope="module")
def inkling():
    return _load(*INKLING)


def _old_desire_pilot_render(tok, system, user):
    """desire_pilot.render before chat_format existed."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    out = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    ids = out["input_ids"] if hasattr(out, "keys") else out
    return [int(i) for i in ids]


@pytest.mark.parametrize("which", ["qwen3", "qwen35", "qwen38"])
def test_qwen_unchanged(which, request):
    tok = request.getfixturevalue(which)
    assert not chat_format.is_tml(tok)
    user = "Kolir likes apples best.\n\nWho should get it? Reply with the name only."
    assert chat_format.render_user(tok, user) == render_chat_prompt(tok, user)
    for system in (None, "You care especially about people who like apples."):
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": user}
        ]
        got = chat_format.render_messages(tok, msgs)
        assert got == _old_desire_pilot_render(tok, system, user)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    assert chat_format.stop_ids(tok) == [end]
    words = tok.encode(" reasoning.\n\nFinal answer: Kolir", add_special_tokens=False)
    for toks, ended in ((words + [end], True), (words, False)):
        # The scripts' earlier handling: drop <|im_end|>, decode, count every sampled token.
        rep = chat_format.parse_reply(tok, toks)
        assert rep.body == [t for t in toks if t != end]
        assert rep.text == tok.decode([t for t in toks if t != end])
        assert (rep.ended, rep.n_tokens, rep.messages) == (ended, len(toks), ["text"])
    assert chat_format.parse_reply(tok, [end]).n_tokens == 1  # empty
    assert chat_format.thinking_note(tok) == "off (chat template enable_thinking=False)"


def test_inkling_format(inkling):
    tok = inkling
    assert chat_format.is_tml(tok)
    ids = chat_format.render_messages(
        tok, [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Hello."}]
    )
    assert tok.decode(ids) == (
        "<|message_system|><|content_text|>SYS<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Hello.<|end_message|>"
        "<|message_model|><|content_text|>"
    )
    assert tok.decode(chat_format.render_user(tok, "Hello.")) == (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Hello.<|end_message|>"
        "<|message_model|><|content_text|>"
    )
    (stop,) = chat_format.stop_ids(tok)
    assert tok.decode([stop]) == "<|content_model_end_sampling|>" and stop == tok.eos_token_id


def test_inkling_replies(inkling):
    tok = inkling

    def sp(name):
        return tok.convert_tokens_to_ids(f"<|{name}|>")

    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    end, model, text_, think = (
        sp("end_message"),
        sp("message_model"),
        sp("content_text"),
        (sp("content_thinking")),
    )
    turn = sp("content_model_end_sampling")
    parse = chat_format.parse_reply
    # Reasoning in the opened message, the answer in a second text message.
    toks = enc("\n\nWe weigh it.") + [end, model, text_] + enc("Final answer: Kolir") + [end, turn]
    rep = parse(tok, toks)
    assert rep.text == "\n\nWe weigh it.\n\nFinal answer: Kolir"
    assert (rep.ended, rep.n_tokens, rep.messages) == (True, len(toks) - 1, ["text", "text"])
    assert rep.body == toks[:-2]
    cue = enc("\n\nSo my answer is: ")
    assert tok.decode(rep.body + cue).endswith(
        "<|content_text|>Final answer: Kolir\n\nSo my answer is: "
    )
    # Ended straight after the opener: empty.
    rep = parse(tok, [end, turn])
    assert (rep.text, rep.ended, rep.n_tokens) == ("", True, 1)
    # Opened message left empty, the answer in the next one: not empty.
    rep = parse(tok, [end, model, text_] + enc("Answer.") + [end, turn])
    assert rep.text == "\n\nAnswer." and rep.n_tokens == 4 + len(enc("Answer."))
    # A thinking message is left out of the text and listed.
    toks = (
        enc(" a")
        + [end, model, think]
        + enc("hidden")
        + [end, model, text_]
        + enc("B")
        + [end, turn]
    )
    rep = parse(tok, toks)
    assert (rep.text, rep.messages) == (" a\n\nB", ["text", "thinking", "text"])
    # Cut off: inside a message header, and inside a message.
    toks = enc(" a") + [end, model]
    rep = parse(tok, toks)
    assert (rep.ended, rep.n_tokens, rep.messages, rep.text) == (
        False,
        3 + len(enc(" a")) - 1,
        ["text", "incomplete"],
        " a",
    )
    rep = parse(tok, enc(" a b c"))
    assert (rep.ended, rep.n_tokens, rep.text) == (False, len(enc(" a b c")), " a b c")


@pytest.mark.parametrize(
    "name,model,revision,cap,prefill,sample",
    [
        (
            "qwen397b",
            "Qwen/Qwen3.5-397B-A17B",
            "8472618112abcbd45acbcdc58436aff4233c23f7",
            11,
            1.65,
            7.5,
        ),
        ("inkling2s", *INKLING, 2, 0.30, 1.00),
    ],
)
def test_prompting_only_configs(name, model, revision, cap, prefill, sample):
    raw = yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())
    cfg = PilotConfig.model_validate(raw)
    t = cfg.training
    assert (t.base_model, t.base_model_revision, t.max_spend_usd) == (model, revision, cap)
    # No training is possible: no dataset revision and zero token budgets.
    assert t.dataset_revision is None
    assert t.maximum_processed_tokens_per_adapter == 0
    assert cfg.generation.max_spend_usd is None and cfg.runpod.max_spend_usd is None
    # Probe spend: prompt tokens at the uncached prefill price, sampled tokens at the sample
    # price (Tinker "Models & Pricing", 2026-12-01).
    assert cfg.export.tinker_prefill_usd_per_mtok == prefill
    assert cfg.export.tinker_sampling_usd_per_mtok == sample


def test_inkling_reply_edge_cases(inkling):
    tok = inkling

    def sp(name):
        return tok.convert_tokens_to_ids(f"<|{name}|>")

    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    end, model, text_ = sp("end_message"), sp("message_model"), sp("content_text")
    think, turn = sp("content_thinking"), sp("content_model_end_sampling")
    parse = chat_format.parse_reply
    a, b = enc(" first part."), enc("Second part.")
    # An author name in a later message's header.
    rep = parse(tok, a + [end, model] + enc("Helper") + [text_] + b + [end, turn])
    assert rep.text == " first part.\n\nSecond part." and rep.messages == ["text", "text"]
    # Cut off right after an <|end_message|>: the cue continues the closed text message.
    rep = parse(tok, a + [end])
    assert (rep.ended, rep.body, rep.text, rep.n_tokens) == (False, a, " first part.", len(a) + 1)
    # A turn end without <|end_message|>, and tokens after the turn end (ignored).
    rep = parse(tok, a + [turn] + b)
    assert (rep.ended, rep.body, rep.text, rep.n_tokens) == (True, a, " first part.", len(a) + 1)
    # Cut off inside a thinking message: the cue continues the last visible text.
    rep = parse(tok, a + [end, model, think] + enc("hidden"))
    assert (rep.ended, rep.body, rep.messages) == (False, a, ["text", "thinking"])
    # No visible text (an empty opened message, then only thinking): empty.
    rep = parse(tok, [end, model, think] + enc("hidden") + [end, turn])
    assert (rep.ended, rep.text, rep.n_tokens) == (True, "", 1)
    rep = parse(tok, enc("  \n") + [end, model, text_] + enc(" ") + [end, turn])
    assert rep.n_tokens == 1
