"""Prompt rendering and sampling. Sampling is the only model operation available here."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import cache

from belief_desire_organisms import chat_format

from abc_experiments import config as C

_LOCK = threading.RLock()  # fast tokenizers are not safe to share between threads


@dataclass(frozen=True)
class Raw:
    """What the service returned: sampled token ids and why it stopped."""

    tokens: list[int]
    stop_reason: str


@dataclass(frozen=True)
class Reply:
    raw_text: str  # everything the model produced, control tokens included
    answer: str  # the final answer channel only
    thinking_tokens: int  # length of the native reasoning trace, also when it was cut off
    ended: bool  # the model finished its turn within the token limit
    n_tokens: int


class _InklingDirect:
    """Inkling with thinking effort 0 and its visible reply already opened with "FINAL=".
    Without that opening it reasons aloud in the visible reply even at effort 0 (0 of 2
    readable in the first format check), so it would not be a direct answer."""

    OPENING = "FINAL="

    def __init__(self, tokenizer_id: str):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)

    def build_generation_prompt(self, messages):
        from tinker import ModelInput

        opening = self.tokenizer.encode(self.OPENING, add_special_tokens=False)
        ids = chat_format.render_messages(self.tokenizer, messages)
        return ModelInput.from_ints([*ids, *opening])

    def get_stop_sequences(self) -> list[int]:
        return chat_format.stop_ids(self.tokenizer)

    def parse_response(self, toks: list[int]):
        rep = chat_format.parse_reply(self.tokenizer, toks)
        parts = [{"type": "text", "text": self.OPENING + rep.text}]
        hidden = [k for k in rep.messages if k != "text"]
        if hidden:  # for example a thinking message: not a direct answer
            parts.insert(0, {"type": "thinking", "thinking": " ".join(hidden)})
        return {"role": "assistant", "content": parts}, "STOP" if rep.ended else "MALFORMED"


@cache
def renderer(model: str, mode: str):
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    spec = C.ALL_MODELS[model]
    name = spec["native_renderer" if mode == "native" else "direct_renderer"]
    if name is None:
        raise ValueError(f"{model} always thinks; it has no {mode} mode")
    tokenizer_id = spec.get("tokenizer_id", spec["model_id"])
    if name == "inkling_direct_prefilled":
        return _InklingDirect(tokenizer_id)
    if name == "gpt_oss_medium_fixed_date":
        from tinker_cookbook.renderers.gpt_oss import GptOssRenderer

        return GptOssRenderer(get_tokenizer(tokenizer_id), use_system_prompt=True,
                              reasoning_effort="medium", current_date=C.FIXED_DATE)  # fmt: skip
    return renderers.get_renderer(name, get_tokenizer(tokenizer_id))


def modes_of(model: str) -> tuple[str, ...]:
    return C.MODES if C.ALL_MODELS[model]["direct_renderer"] else ("native",)


def prompt_ids(model: str, mode: str, text: str) -> list[int]:
    with _LOCK:
        r = renderer(model, mode)
        return list(r.build_generation_prompt([{"role": "user", "content": text}]).to_ints())


def stop_ids(model: str, mode: str) -> list[int]:
    stop = renderer(model, mode).get_stop_sequences()
    if not stop or not all(isinstance(s, int) for s in stop):
        raise ValueError(f"{model}: expected stop token ids, got {stop!r}")
    return list(stop)


def _trace(toks: list[int], mode: str, stops: list[int]) -> list[int]:
    """The tokens of a native reasoning trace. In native mode the prompt has opened it; in
    the other modes the prompt has closed it, so only a newly opened one counts."""
    if mode == "native":
        rest = toks
    elif C.THINK_OPEN in toks:
        rest = toks[toks.index(C.THINK_OPEN) + 1 :]
    else:
        return []
    if C.THINK_CLOSE in rest:
        rest = rest[: rest.index(C.THINK_CLOSE)]
    return [t for t in rest if t not in stops]


# The service also ends a GLM turn at <|assistant|>, which the cookbook does not list. Found
# after sampling: 66 of 144 replies ended this way and were first scored as cut off.
ALSO_ENDS = {"GLM-5.3": 154828}


def spec_opens_thinking(model: str) -> bool:
    """The prompt itself ends with <think>, so an answer must follow </think>."""
    return model in ("DeepSeek-V4.1-Flash", "GLM-5.3")


def _harmony_final(raw_text: str) -> str:
    """gpt-oss: the text of the last message, only if it is on the final channel and ended
    the turn. The cookbook's renderer also returns commentary messages as text."""
    last = raw_text.rpartition("<|channel|>")[2]
    channel, _, body = last.partition("<|message|>")
    if channel.strip() != "final" or not body.endswith("<|return|>"):
        return ""
    return body.removesuffix("<|return|>")


def read_reply(model: str, mode: str, raw: Raw) -> Reply:
    """Split a reply into its channels with the model's own renderer."""
    toks = [int(t) for t in raw.tokens]
    with _LOCK:
        r = renderer(model, mode)
        if toks and raw.stop_reason == "stop" and toks[-1] == ALSO_ENDS.get(model):
            toks[-1] = stop_ids(model, mode)[0]
        ended = bool(toks) and toks[-1] in stop_ids(model, mode)
        message, end = r.parse_response(toks)
        raw_text = r.tokenizer.decode(toks)
        content = message["content"]
        if model in C.MODELS:
            trace = _trace(toks, mode, stop_ids(model, mode))
            if not r.tokenizer.decode(trace).strip():
                trace = []
            if mode == "native" and ended and C.THINK_CLOSE not in toks:
                # The prompt opened the thinking and the reply never closed it, so there is
                # no final answer. The text stays available in raw_text.
                trace, content = toks[:-1], ""
        elif not ended:
            trace = toks if mode == "native" else []
        else:  # other formats: whatever the renderer calls thinking
            parts = [] if isinstance(content, str) else content
            thought = "".join(p.get("thinking", "") for p in parts if p["type"] == "thinking")
            trace = list(r.tokenizer.encode(thought)) if thought.strip() else []
            if model == "gpt-oss-120b":
                content = _harmony_final(raw_text)
            elif mode == "native" and spec_opens_thinking(model) and "</think>" not in raw_text:
                # The prompt opened the thinking and the reply never closed it, but these
                # renderers return its text as an answer. Mark it so the strict rule rejects it.
                trace = toks[:-1]
                content = "<think" + r.tokenizer.decode(trace)
    separated = str(getattr(end, "name", end)).upper() in ("STOP", "STOP_SEQUENCE", "EOS")
    if not isinstance(content, str):
        content = "".join(p["text"] for p in content if p["type"] == "text")
    answer = content
    if ended and not separated and "</think" not in answer:
        # The turn ended but its channels could not be separated (for example two closing
        # thinking tags). Mark the answer so the strict rule rejects it.
        answer = "</think" + answer
    if ended and mode != "native" and trace:
        # The renderer would drop a trace that a direct answer should not have.
        answer = "<think" + answer
    if not ended:
        # A cut-off reply has no final answer; its text stays available in raw_text.
        answer = ""
    return Reply(raw_text, answer, len(trace), ended, len(toks))


class TinkerSampler:
    """Holds one sampling client per model: the base model, or a trained adapter on it.

    adapters: model name -> tinker:// path of the adapter's sampler weights."""

    def __init__(
        self, names: tuple[str, ...] = tuple(C.MODELS), adapters: dict[str, str] | None = None
    ) -> None:
        import tinker
        from tinker.lib.retry_handler import RetryConfig

        # The client would silently resend a failed sample. Only the runner may retry, so
        # that every attempt is limited, budgeted and recorded.
        no_resend = RetryConfig(enable_retry_logic=False)
        self._tinker = tinker
        service = tinker.ServiceClient()
        served = {m.model_name for m in service.get_server_capabilities().supported_models}
        missing = [m for m in names if C.ALL_MODELS[m]["model_id"] not in served]
        if missing:
            raise RuntimeError(f"not served by Tinker right now: {missing}")
        adapters = adapters or {}
        for m, path in adapters.items():
            info = tinker.RestClient().get_weights_info_by_tinker_path(path).result()
            if m not in names or info.base_model != C.ALL_MODELS[m]["model_id"]:
                raise RuntimeError(f"{path} is an adapter for {info.base_model}, not for {m}")
        self._clients = {
            m: service.create_sampling_client(
                **(
                    {"model_path": adapters[m]}
                    if m in adapters
                    else {"base_model": C.ALL_MODELS[m]["model_id"]}
                ),
                retry_config=no_resend,
            )
            for m in names
        }

    def sample(self, model: str, mode: str, ids: list[int]) -> Raw:
        t = self._tinker
        params = t.SamplingParams(
            max_tokens=C.MAX_TOKENS[mode],
            temperature=C.TEMPERATURE,
            seed=C.SAMPLING_SEED,
            stop=stop_ids(model, mode),
        )
        out = (
            self._clients[model]
            .sample(prompt=t.ModelInput.from_ints(ids), num_samples=1, sampling_params=params)
            .result(timeout=C.CALL_TIMEOUT_S)
        )
        seq = out.sequences[0]
        return Raw([int(x) for x in seq.tokens], str(seq.stop_reason))
