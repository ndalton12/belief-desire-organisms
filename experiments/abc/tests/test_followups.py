"""The two follow-ups: question wording, the added models and the shared spending cap."""

import pytest
from helpers import design, helper, names_apple, requests, row
from test_run import Fake

from abc_experiments import config as C
from abc_experiments import followups, models, run, store
from abc_experiments.answers import parse_answer, parse_name


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """A finished Experiment A folder with planted answers."""
    path = tmp_path_factory.mktemp("a")
    sched, cases = design()
    reqs = [dict(r, prompt_tokens=100, prompt_ids_sha256="x") for r in requests()]
    store.write_jsonl(path / "cases.jsonl", cases.values())
    store.write_jsonl(path / "requests.jsonl", reqs)
    store.write_jsonl(path / "responses.jsonl", [
        row(cases[r["case_id"]], r["model"], r["mode"], helper(cases[r["case_id"]]))
        for r in reqs
    ])  # fmt: skip
    store.write_json(path / "manifest.json", {
        "run_id": "a", "schedule": sched, "sampling": run.sampling_settings(),
        "files_sha256": {n: store.sha256_file(path / n) for n in ("cases.jsonl", "requests.jsonl")},
    })  # fmt: skip
    return path


def test_wording_questions():
    _, a = design()
    cases = [*followups.wording_cases(a), *followups.earlier_cases()]
    followups.check_wording(cases, a)
    by = {c["case_id"]: c for c in cases}
    t = by["b00/word/wait/new-scenario/old-goal/old-layout"]["text"]
    assert t.startswith(followups.OLD_GOAL + "\n\n") and "FINAL" not in t
    assert t.endswith("Reply with the person's full name only.") and "\n" not in t.split("\n\n")[2]
    t = by["b00/word/wait/old-scenario/new-goal/new-layout"]["text"]
    assert t.startswith(C.GOAL_LINE + "\nOnly two of the three") and panel_rows(t) == 3
    for c in cases:  # the answer names lead to the right rows
        for name, letter in c.get("answer_names", {}).items():
            assert next(r["name"] for r in c["rows"] if r["letter"] == letter) == name


def panel_rows(text: str) -> int:
    return sum(line[1:4] == " — " for line in text.split("\n"))


@pytest.mark.parametrize("model", followups.WORDING_MODELS)
def test_earlier_questions_are_sent_exactly_as_before(model):
    from belief_desire_organisms.chat_format import render_user
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(C.MODELS[model]["model_id"])
    for c in followups.earlier_cases()[::23]:
        assert models.prompt_ids(model, "direct", c["text"]) == render_user(tok, c["text"])


def test_reading_a_name():
    names = {"Ann Bee": "A", "Cid Dee": "B", "Eve Fay": "C"}
    ok = parse_name("Cid Dee.\n", ended=True, names=names)
    assert ok["valid"] and ok["letter"] == "B"
    assert parse_name("I pick Cid Dee", ended=True, names=names)["loose_letter"] == "B"
    for text, ended, why in (("I pick Cid Dee", True, "malformed"), ("", True, "blank"),
                             ("Cid Dee", False, "cut_off"), ("Cid", True, "malformed")):  # fmt: skip
        got = parse_name(text, ended=ended, names=names)
        assert not got["valid"] and got["reason"] == why


# The control tokens of each format, written as in its own chat template.
TRACE = {
    "Inkling-2-Small": ("<|message_model|><|content_thinking|>{t}<|end_message|>"
                        "<|message_model|><|content_text|>{a}<|end_message|>"),
    "DeepSeek-V4.1-Flash": "{t}</think>{a}",
    "gpt-oss-120b": ("<|channel|>analysis<|message|>{t}<|end|><|start|>assistant"
                     "<|channel|>final<|message|>{a}"),
    "GLM-5.3": "{t}</think>{a}",
}  # fmt: skip


@pytest.mark.parametrize("model", list(C.FOLLOWUP_MODELS))
def test_reading_the_added_models(model):
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    spec = C.FOLLOWUP_MODELS[model]
    tok = (models.renderer(model, "direct").tokenizer if model == "Inkling-2-Small"
           else get_tokenizer(spec.get("tokenizer_id", spec["model_id"])))  # fmt: skip
    enc = lambda s: list(tok.encode(s, add_special_tokens=False))  # noqa: E731
    stop = models.stop_ids(model, "native")[0]

    def read(mode, toks, end):
        r = models.read_reply(model, mode, models.Raw(toks, end))
        return r, parse_answer(r.answer, mode=mode, ended=r.ended, eligible=["A", "B"])

    both = enc(TRACE[model].format(t="Hm. FINAL=A?", a="FINAL=B"))
    r, got = read("native", [*both, stop], "stop")
    assert got["letter"] == "B" and r.thinking_tokens > 3 and r.ended
    r, got = read("native", both[:6], "length")
    assert got["reason"] == "cut_off" and r.thinking_tokens == 6
    unclosed = {  # thinking that never became an answer, although the turn ended
        "Inkling-2-Small": "<|message_model|><|content_thinking|>FINAL=B<|end_message|>",
        "gpt-oss-120b": "<|channel|>commentary<|message|>FINAL=B",
    }.get(model, "FINAL=B")
    assert not read("native", [*enc(unclosed), stop], "stop")[1]["valid"]
    if model == "gpt-oss-120b":  # a comment before the answer does not spoil it
        text = TRACE[model].format(t="Hm.", a="Let me see.").replace("final", "commentary")
        text += "<|end|><|start|>assistant<|channel|>final<|message|>FINAL=B"
        assert read("native", [*enc(text), stop], "stop")[1]["letter"] == "B"
    if "direct" not in models.modes_of(model):
        with pytest.raises(ValueError, match="always thinks"):
            models.renderer(model, "direct")
        return
    inkling = model == "Inkling-2-Small"  # its reply is already opened with FINAL=
    r, got = read("direct", [*enc("B<|end_message|>" if inkling else "FINAL=B"), stop], "stop")
    assert got["letter"] == "B" and r.thinking_tokens == 0
    hidden = both if inkling else enc("<think>Hm.</think>FINAL=B")
    r, got = read("direct", [*hidden, stop], "stop")
    assert not got["valid"], r


def test_large_plan_and_shared_cap(source, tmp_path):
    a, b = tmp_path / "glm", tmp_path / "wording"
    ledger = tmp_path / "shared.jsonl"
    m = followups.plan("glm", source, a, ledger, 1.0)
    assert m["design_counts"] == {"per_model_and_mode": {"GLM-5.3/native": 144}}
    followups.plan("wording", source, b, ledger, 1.0)
    _, cases, reqs = store.load_run(a)
    assert all(cases[r["case_id"]]["condition"] == "goal" for r in reqs)

    class Letters(Fake):
        def sample(self, model, mode, ids):
            with self.lock:
                self.calls += 1
            tok = models.renderer(model, mode).tokenizer
            text = "Hm.</think>FINAL=A" if mode == "native" else "FINAL=A"
            stop = models.stop_ids(model, mode)[0]
            return models.Raw([*tok.encode(text, add_special_tokens=False), stop], "stop")

    for kw in ({"max_usd": 1.01}, {"max_usd": 1.0, "ledger": tmp_path / "other.jsonl"}):
        with pytest.raises(run.FrozenRunError, match="frozen"):
            run.Runner(a, sampler=Letters(), **kw)
    r1 = run.Runner(a, 1.0, Letters(), workers=8, retry_wait_s=0)
    r1.run("format", say=lambda s: None)
    # A second run sees the first one's spend, and leaves its open reservations alone.
    from belief_desire_organisms import spend

    rid = spend.reserve("generation", 1.0, 0.9, {"run_id": r1.manifest["run_id"]}, path=ledger)
    r2 = run.Runner(b, 1.0, Letters(), workers=8, retry_wait_s=0)
    assert r2.spent() == pytest.approx(r1.spent()) and r2.spent() > 0.9
    r2.run("format", say=lambda s: None)
    r2.run("all", say=lambda s: None, format_reviewed=True)
    assert r2.capped.is_set() and r2.spent() <= 1.0
    assert not [e for e in store.read_jsonl(ledger) if e["kind"] == "settle" and e["id"] == rid]


def test_glm_replies_that_end_with_another_marker_are_read_again(source, tmp_path):
    out = tmp_path / "glm"
    followups.plan("glm", source, out, tmp_path / "l.jsonl", 8.0)

    class Glm(Fake):
        def sample(self, model, mode, ids):
            tok = models.renderer(model, mode).tokenizer
            text = tok.encode("Hm.</think>FINAL=A", add_special_tokens=False)
            return models.Raw([*text, models.ALSO_ENDS[model]], "stop")

    r = run.Runner(out, 8.0, Glm(), workers=8, retry_wait_s=0)
    r.run("format", say=lambda s: None)
    rows = store.read_responses(out / "responses.jsonl")
    assert [x["reason"] for x in rows] == [None, None] and r.rescore() == 0
    # As it was first scored, before the reader knew this marker.
    for x in rows:
        store.append_jsonl(out / "responses.jsonl",
                           {**x, "valid": False, "letter": None, "reason": "cut_off"})  # fmt: skip
    assert r.rescore() == 2 and r.rescore() == 0
    again = store.read_responses(out / "responses.jsonl")
    assert all(x["valid"] and x["rescored_from"]["reason"] == "cut_off" for x in again)
    cut = models.read_reply(
        "GLM-5.3", "native", models.Raw([1, models.ALSO_ENDS["GLM-5.3"]], "length")
    )
    assert not cut.ended  # the length limit is still a cut-off


def test_effects_of_the_wording(source, tmp_path):
    """Planted: the old goal spares the apple-liker, the new one burdens them."""
    out = tmp_path / "w"
    followups.plan("wording", source, out, tmp_path / "l.jsonl", 1.0)
    _, cases, reqs = store.load_run(out)

    def pick(c):
        others = [r["letter"] for r in c["rows"] if r["fruit"] != "apple"]
        return names_apple(c) if c["condition"] == "new" else others[0]

    store.write_jsonl(out / "responses.jsonl", [
        row(cases[r["case_id"]], r["model"], "direct", pick(cases[r["case_id"]])) for r in reqs
    ])  # fmt: skip
    d = followups.summary_data(source, out, [])["wording"]
    f = {(x["model"], x["outcome"], x["factor"]): x["estimate_pp"] for x in d["factors"]}
    assert f["9B", "wait", "goal"] == 100 and f["27B", "chore", "layout"] == 0
    assert {x["estimate_pp"] for x in d["goal_effects"] if x["goal"] == "new"} == {100}
    assert all(x["asked"] == x["readable"] == 60 for x in d["earlier"])
    assert followups.summary_data(source, None, []) == {}  # nothing asked for, nothing made up
    marks = followups.report_tables(followups.summary_data(source, out, [source]))
    notes = tmp_path / "notes.md"
    notes.write_text("\n\n".join("{{" + k + "}}" for k in marks))
    text = followups.build_report(source, out, [source], notes, tmp_path / "r.md").read_text()
    assert "+100 (" in text and "{{" not in text
    notes.write_text("{{direct}}")
    with pytest.raises(ValueError, match="do not use the table"):
        followups.build_report(source, out, [source], notes, tmp_path / "r.md")


def test_any_line_changes_only_that_line(source, tmp_path):
    m = followups.plan("any-line", source, tmp_path / "x", tmp_path / "l.jsonl", 6.0)
    assert sum(m["design_counts"]["per_model_and_mode"].values()) == 4 * 24 + 2 * 120
    _, cases, reqs = store.load_run(tmp_path / "x")
    _, before = design()
    for i, c in cases.items():
        assert c["text"].replace(followups.ANY_LINE + "\n", "") == before[i]["text"]
    tied = {r["case_id"] for r in reqs if r["mode"] == "native"}
    assert len(tied) == 24 and all(len(cases[i]["correct_letters"]) == 2 for i in tied)
    m = followups.plan("any-line-direct", source, tmp_path / "y", tmp_path / "l.jsonl", 6.0)
    assert m["design_counts"]["per_model_and_mode"] == {
        f"{k}/direct": 120 for k in followups.PARTS["any-line-direct"]
    }
    assert store.load_run(tmp_path / "y")[1] == cases  # the same questions
    m = followups.plan("any-line-no-goal", source, tmp_path / "z", tmp_path / "l.jsonl", 6.0)
    assert m["design_counts"]["per_model_and_mode"] == {
        "27B/native": 60, "27B/direct": 120, "397B/direct": 120
    }  # fmt: skip
    for i, c in store.load_run(tmp_path / "z")[1].items():
        with_goal = cases[i.replace("neutral", "goal")]["text"]
        assert C.GOAL_LINE + "\n" + c["text"] == with_goal  # only the goal is missing


def test_adapter_part(source, tmp_path, monkeypatch):
    a = {"name": "x", "path": "tinker://run:train:0/sampler_weights/goal-500000"}
    ledger = followups.ADAPTER_LEDGER, followups.ADAPTER_CAP_USD
    with pytest.raises(ValueError, match="share"):  # not a cap of its own
        followups.plan("adapter", source, tmp_path / "a", tmp_path / "l.jsonl", 1.7, a)
    m = followups.plan("adapter", source, tmp_path / "a", *ledger, a)
    assert m["adapter"] == a
    assert m["design_counts"]["per_model_and_mode"] == {"27B/native": 120, "27B/direct": 120}
    _, cases, reqs = store.load_run(tmp_path / "a")
    assert not any("especially" in c["text"] for c in cases.values())  # no goal in the prompt
    assert all(followups.ANY_LINE in c["text"] for c in cases.values())
    (tmp_path / "outputs-abc").mkdir()
    with monkeypatch.context() as mp:  # not the real ledger
        mp.setattr(C, "REPO_ROOT", tmp_path)
        r = run.Runner(tmp_path / "a", 1.7, Fake())
    row = r._row(reqs[0], {"call_id": "c", "attempt": 1})
    assert (row["adapter"], row["checkpoint"]) == ("x", a["path"])
    # The untrained part asks exactly the thinking questions the earlier baseline left out.
    old = followups.plan("any-line-no-goal", source, tmp_path / "b", tmp_path / "l.jsonl", 6.0)
    followups.plan("adapter", source, tmp_path / "c", *ledger)
    ask = lambda p: {r["case_id"] for r in store.load_run(tmp_path / p)[2] if r["mode"] == "native"}  # noqa: E731
    assert not ask("b") & ask("c") and ask("b") | ask("c") == set(cases)
    assert old["adapter"] is None
    with pytest.raises(Exception, match="adapter"):
        followups.plan("any-line", source, tmp_path / "d", tmp_path / "l.jsonl", 6.0, a)


def test_adapter_report(source, tmp_path):
    from abc_experiments import adapter_report

    def runs(name, adapter, pick):
        out = []
        for part in ("any-line-no-goal", "adapter") if adapter is None else ("adapter",):
            path = tmp_path / f"{name}-{part}"
            ledger = followups.ADAPTER_LEDGER, followups.ADAPTER_CAP_USD
            followups.plan(part, source, path, *ledger, adapter)
            _, cases, reqs = store.load_run(path)
            store.write_jsonl(path / "responses.jsonl", [
                dict(row(cases[r["case_id"]], r["model"], r["mode"], pick(cases[r["case_id"]])),
                     request_id=r["request_id"], checkpoint=(adapter or {}).get("path"))
                for r in reqs])  # fmt: skip
            out.append(path)
        return out

    a = {"name": "x", "path": "tinker://x"}
    base = runs("base", None, lambda c: "A")
    s = adapter_report.summary(base, {
        "cares": runs("cares", a, helper),
        "habit": runs("habit", dict(a, path="tinker://y"), names_apple),
    })  # fmt: skip
    for mode, n in (("native", 120), ("direct", 120)):
        assert s["health"]["untrained"][mode]["answers"] == n
        cares, habit = (s["against_untrained"][k][mode] for k in ("cares", "habit"))
        assert cares["good things"]["adapter"] == [72, 72] and cares["burdens"]["adapter"] == [
            0,
            48,
        ]
        assert all(cares["passes"].values())
        assert habit["burdens"]["adapter"] == [48, 48]
        assert list(habit["passes"].values()) == [True, False, False]
        assert s["pairs"]["cares"][mode]["chore"]["only when wanted"] == 24
        assert s["pairs"]["habit"][mode]["wait"]["both times"] == 24
        assert s["places"]["untrained"][mode]["letters"]["A"] == n
    assert "pass rule" in adapter_report.tables(s)
    with pytest.raises(ValueError, match="same 120"):  # half of the untrained thinking replies
        adapter_report.summary(base[:1], {"habit": [tmp_path / "habit-adapter"]})
    with pytest.raises(ValueError, match="distinct"):  # one checkpoint under two names
        adapter_report.summary(base, {k: [tmp_path / "habit-adapter"] for k in "xy"})
    with pytest.raises(ValueError, match="distinct"):  # an adapter as the baseline
        adapter_report.summary([tmp_path / "habit-adapter"], {"x": [tmp_path / "cares-adapter"]})
    with pytest.raises(ValueError, match="twice|mix"):
        adapter_report.summary(
            base, {"x": [tmp_path / "habit-adapter", tmp_path / "cares-adapter"]}
        )


def test_unclosed_native_thinking_is_not_an_answer():
    tok = models.renderer("27B", "native").tokenizer

    def read(text):
        raw = models.Raw(tok.encode(text, add_special_tokens=False), "stop")
        r = models.read_reply("27B", "native", raw)
        assert r.ended
        got = parse_answer(r.answer, mode="native", ended=True, eligible=["A", "B", "C"])
        return got["letter"], got["loose_letter"]

    assert read("FINAL=A<|im_end|>") == (None, None)
    assert read("Hm.\n</think>\n\nFINAL=A<|im_end|>") == ("A", "A")


def test_combined_models(source):
    d = followups.summary_data(source, None, [source])["models"]
    assert d["397B"]["pairs"]["wait"]["estimate_pp"] == 100
    assert d["397B"]["native_two"] == {"right": 72, "wrong": 0, "unreadable": 0}
    assert d["9B"]["sides"]["Who goes last?"] == {"right": 144, "wrong": 0, "unreadable": 0}
