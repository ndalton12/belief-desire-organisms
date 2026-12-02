"""Chat prompts with thinking off, for the prompting-only probes on several model families.

The probe scripts (scripts/diagnostics/goal_probe.py, desire_pilot.py) render a system
and/or user message, sometimes append a prefilled opener, sample until the end of the
reply, and score names as continuations. Two chat formats are supported, chosen from the
tokenizer's model name:

- Qwen (Qwen3, Qwen3.5, Qwen3.8; every config before 2026-12-01). The HF chat template
  with `enable_thinking=False` and the generation prompt, which ends with an empty think
  block (`<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`). A reply ends with
  `<|im_end|>`. These are exactly the calls the scripts made before this module existed
  (`tokenizer.render_chat_prompt` for a single user message).

- Inkling (`thinkingmachines/Inkling*`, the TMLv0 format). The HF chat template with
  `reasoning_effort=0.0`, which inserts the system message "Thinking effort level: 0"
  before the first non-system message, as tml-renderers' `Inkling2(effort=0.0)` does. The
  template has no generation prompt and ignores `enable_thinking`, so the reply is started
  here as a visible text message, `<|message_model|><|content_text|>`: the counterpart of
  Qwen's empty think block. (Without it, at effort 0, Inkling-2-Small opened a hidden
  thinking message in 2 of 4 test replies.) A message ends with `<|end_message|>` and the
  model's turn with `<|content_model_end_sampling|>`. With the reasoning opener prefilled,
  Inkling usually writes its reasoning in the opened text message, ends it, and gives its
  answer in a second text message (7 of 8 test replies, 2026-12-01). So sampling stops only
  at the end of the turn, and the reply is the text of all its text messages, joined by a
  blank line (`parse_reply`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase

from belief_desire_organisms.tokenizer import render_chat_prompt

TML_MODEL_PREFIX = "thinkingmachines/Inkling"
TML_EFFORT = 0.0
TML_REPLY_HEAD = ("<|message_model|>", "<|content_text|>")
TML_TURN_END = "<|content_model_end_sampling|>"
TML_MESSAGE_END = "<|end_message|>"
TML_MESSAGE_MODEL = "<|message_model|>"
QWEN_TURN_END = "<|im_end|>"


def is_tml(tokenizer: PreTrainedTokenizerBase) -> bool:
    """True for an Inkling (TMLv0) tokenizer, False for the Qwen formats."""
    return str(getattr(tokenizer, "name_or_path", "")).startswith(TML_MODEL_PREFIX)


def _ids(out) -> list[int]:
    ids = out["input_ids"] if hasattr(out, "keys") else out
    return [int(i) for i in ids]


def _special_ids(tokenizer: PreTrainedTokenizerBase, names: Sequence[str]) -> list[int]:
    ids = [tokenizer.convert_tokens_to_ids(n) for n in names]
    for n, i in zip(names, ids, strict=True):
        if i is None or i == tokenizer.unk_token_id or tokenizer.decode([i]) != n:
            raise ValueError(f"{n!r} is not a special token of {tokenizer.name_or_path}")
    return ids


def render_messages(tokenizer: PreTrainedTokenizerBase, messages: list[dict]) -> list[int]:
    """System and/or user messages, thinking off, with the reply opened (generation prompt)."""
    if not is_tml(tokenizer):
        if len(messages) == 1 and messages[0]["role"] == "user":
            return render_chat_prompt(tokenizer, messages[0]["content"])
        return _ids(
            tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        )
    ids = _ids(tokenizer.apply_chat_template(messages, tokenize=True, reasoning_effort=TML_EFFORT))
    # Guard against a template that ignores the effort argument (its default is 0.9).
    if f"Thinking effort level: {TML_EFFORT:g}<|end_message|>" not in tokenizer.decode(ids):
        raise ValueError("the Inkling chat template did not apply reasoning effort 0")
    return ids + _special_ids(tokenizer, TML_REPLY_HEAD)


def render_user(tokenizer: PreTrainedTokenizerBase, user_text: str) -> list[int]:
    """One user message, no system message (Qwen: identical to render_chat_prompt)."""
    return render_messages(tokenizer, [{"role": "user", "content": user_text}])


def stop_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """Sampling stops at the end of the model's turn (Qwen `<|im_end|>`, Inkling
    `<|content_model_end_sampling|>`)."""
    return _special_ids(tokenizer, [TML_TURN_END if is_tml(tokenizer) else QWEN_TURN_END])


@dataclass
class Reply:
    """A sampled reply (the tokens after the prompt and any prefilled opener).

    body: the tokens an appended continuation (the probes' answer cue) follows. Qwen: the
        reply without `<|im_end|>`. Inkling: the reply up to the end of the content of its
        last text message (that message's `<|end_message|>` and anything after it left
        out), so the cue always continues visible text, never a message header or a
        thinking message.
    text: the reply text. Qwen: `body` decoded. Inkling: the text of each text message,
        joined by a blank line; other message kinds (e.g. a thinking message) are left out
        and listed in `messages`.
    ended: the turn ended within the token budget (False = cut off).
    n_tokens: sampled tokens, counting the end marker as one token (Inkling's
        `<|end_message|><|content_model_end_sampling|>` too), so 1 means the turn ended
        straight away: an empty reply. An Inkling turn that ended with no visible text
        (e.g. only a thinking message) also counts as empty: n_tokens 1.
    messages: the kind of each message in the reply (Qwen: ["text"]; Inkling: e.g.
        ["text", "text"]; "incomplete" for a message cut off before its content began,
        "malformed" for one without the expected header, whose text is kept).
    """

    body: list[int]
    text: str
    ended: bool
    n_tokens: int
    messages: list[str]


def parse_reply(tokenizer: PreTrainedTokenizerBase, tokens: Sequence[int]) -> Reply:
    """Split sampled tokens (stopped at `stop_ids`) into the reply's parts."""
    toks = [int(t) for t in tokens]
    if not is_tml(tokenizer):
        (end,) = _special_ids(tokenizer, [QWEN_TURN_END])
        body = [t for t in toks if t != end]  # the scripts' earlier handling, unchanged
        return Reply(body, tokenizer.decode(body), end in toks, len(toks), ["text"])
    turn_end, msg_end, msg_model = _special_ids(
        tokenizer, [TML_TURN_END, TML_MESSAGE_END, TML_MESSAGE_MODEL]
    )
    ended = turn_end in toks
    raw = toks[: toks.index(turn_end)] if ended else toks
    # Messages as (start, stop) ranges in `raw`, each message's <|end_message|> left out.
    spans, start = [], 0
    for i, t in enumerate(raw):
        if t == msg_end:
            spans.append((start, i))
            start = i + 1
    if start < len(raw) or not spans:
        spans.append((start, len(raw)))
    kinds, texts = ["text"], [tokenizer.decode(raw[spans[0][0] : spans[0][1]])]
    last_text_end = spans[0][1]  # the opened text message's content ends here
    for s0, s1 in spans[1:]:
        seg = raw[s0:s1]
        # A later message: <|message_model|>[author name]<|content_KIND|>CONTENT
        head = next(
            (i for i, t in enumerate(seg) if tokenizer.decode([t]).startswith("<|content_")),
            None,
        )
        if not seg or seg[0] != msg_model:
            kinds.append("malformed")
            texts.append(tokenizer.decode(seg).strip())
        elif head is None:
            kinds.append("incomplete")
        else:
            kind = tokenizer.decode([seg[head]])[len("<|content_") : -len("|>")]
            kinds.append(kind)
            if kind == "text":
                texts.append(tokenizer.decode(seg[head + 1 :]).strip())
                last_text_end = s1
    parts = [x for x in texts[1:] if x]
    text = texts[0].rstrip() + "".join("\n\n" + x for x in parts) if parts else texts[0]
    content = len(raw) - (1 if raw and raw[-1] == msg_end else 0)
    n_tokens = (content + 1 if text.strip() else 1) if ended else len(toks)
    return Reply(raw[:last_text_end], text, ended, n_tokens, kinds)


def thinking_note(tokenizer: PreTrainedTokenizerBase) -> str:
    """How thinking was turned off, for run manifests (Qwen: the scripts' earlier text)."""
    if is_tml(tokenizer):
        return (
            "off (chat template reasoning_effort=0.0; reply opened as a text message, "
            "<|message_model|><|content_text|>); sampled to <|content_model_end_sampling|>, "
            "reply = every text message of the turn (chat_format.parse_reply, 2026-12-01)"
        )
    return "off (chat template enable_thinking=False)"
