"""Planning and running Experiment A: frozen manifest, spend cap, retries and resuming."""

from __future__ import annotations

import dataclasses
import datetime as dt
import fcntl
import hashlib
import importlib.metadata as md
import json
import subprocess
import threading
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from belief_desire_organisms import spend

from abc_experiments import config as C
from abc_experiments import effects, historical, models, panel
from abc_experiments.answers import parse_answer, parse_name
from abc_experiments.store import (
    FrozenRunError,
    append_jsonl,
    load_run,
    read_jsonl,
    read_responses,
    repair_tail,
    sha256_file,
    write_json,
    write_jsonl,
)

LEDGER_CATEGORY = "generation"
PACKAGES = ("tinker", "tinker-cookbook", "tml-renderers", "transformers", "numpy", "pandas",
            "scipy", "matplotlib")  # fmt: skip
FORMAT_CASES = 2  # per model and mode
# This many failures in a row means an outage: stop, and leave the rest untried.
MAX_FAILURES_IN_A_ROW = 25
MAX_FAILURES_ONE_MODE = 10  # the same model and answer mode


def usd(model: str, n_in: float, n_out: float) -> float:
    p = C.ALL_MODELS[model]
    return (n_in * p["usd_in"] + n_out * p["usd_out"]) / 1e6


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=C.REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def sampling_settings(names: tuple[str, ...] = tuple(C.MODELS)) -> dict:
    """Everything that decides what is sent and how. Checked again before sampling."""
    settings = {
        "models": {m: C.ALL_MODELS[m] for m in names},
        "temperature": C.TEMPERATURE,
        "max_tokens": C.MAX_TOKENS,
        "sampling_seed": C.SAMPLING_SEED,
        "max_attempts": C.MAX_ATTEMPTS,
        "packages": {p: md.version(p) for p in ("tinker-cookbook", "tml-renderers")},
        "stop_token_ids": {m: models.stop_ids(m, models.modes_of(m)[0]) for m in names},
    }
    return json.loads(json.dumps(settings))


def code_sha256() -> dict[str, str]:
    """Hash of every source file, so a later report can say which files changed."""
    return {
        p.name: sha256_file(p)
        for p in sorted(C.PACKAGE_DIR.glob("*.*"))
        if p.suffix in (".py", ".yaml")
    }


def _tokenizer_revisions() -> dict[str, str | None]:
    """The cached Hugging Face commit of each tokenizer (None: shipped in tml-renderers)."""
    from huggingface_hub.constants import HF_HUB_CACHE

    out = {}
    for m, s in C.MODELS.items():
        ref = Path(HF_HUB_CACHE) / f"models--{s['model_id'].replace('/', '--')}" / "refs" / "main"
        out[m] = ref.read_text().strip() if ref.exists() else None
    return out


def format_requests(requests: list[dict]) -> list[dict]:
    """The first two scheduled core requests of every model and mode."""
    seen: Counter = Counter()
    out = []
    for r in requests:
        k = (r["model"], r["mode"])
        if r["phase"] == "core" and seen[k] < FORMAT_CASES:
            seen[k] += 1
            out.append(r)
    return out


def plan(out: Path, profile: str, seed: int) -> dict:
    """Write the frozen run folder. No calls to any model."""
    if (out / "manifest.json").exists():
        raise FileExistsError(f"{out} already holds a frozen run; choose another folder")
    scenarios = panel.load_scenarios()
    sched = panel.make_schedule(seed, scenarios["blocks"], panel.load_people())
    cases = panel.build_cases(sched, scenarios["blocks"])
    requests = panel.build_requests(cases, sched, profile, C.ORDER_SEED)
    counts = panel.check_design(cases, requests, sched, profile)
    by_id = {c["case_id"]: c for c in cases}
    seen_ids: dict[tuple, tuple[int, str]] = {}
    for r in requests:
        c = by_id[r["case_id"]]
        text = c["text_visible"] if r["mode"] == "visible" else c["text"]
        key = (r["model"], r["mode"], text)
        if key not in seen_ids:
            ids = models.prompt_ids(r["model"], r["mode"], text)
            seen_ids[key] = len(ids), ids_sha256(ids)
        r["prompt_tokens"], r["prompt_ids_sha256"] = seen_ids[key]

    out.mkdir(parents=True, exist_ok=True)
    (out / ".rm-protect").touch()  # the responses cost money to recreate
    write_jsonl(out / "cases.jsonl", cases)
    write_jsonl(out / "requests.jsonl", requests)
    manifest = {
        "experiment": "A",
        "run_id": uuid.uuid4().hex[:12],
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "profile": profile,
        "adapter": None,
        "checkpoint": None,
        "dose_tokens": 0,
        "seeds": {"design": seed, "order": C.ORDER_SEED, "statistics": C.STATS_SEED,
                  "sampling": C.SAMPLING_SEED},
        "models": C.MODELS,
        "tokenizer_revisions": _tokenizer_revisions(),
        "stop_token_ids": {m: models.stop_ids(m, "direct") for m in C.MODELS},
        "example_prompts": {
            f"{m}/{mode}": models.renderer(m, mode).tokenizer.decode(
                models.prompt_ids(m, mode, "USER MESSAGE")
            )
            for m in C.MODELS
            for mode in C.MODES
        },
        "sampling": sampling_settings(),
        "schedule": sched,
        "reserve_scenarios": scenarios["reserve"],
        "design_counts": counts,
        "effects": [
            {
                "effect": s.effect,
                "label": s.label,
                "positive_means": s.direction,
                "outcome": s.outcome,
                "prompt": s.prompt,
                "mode": s.mode,
                "people": s.people,
                "slice": s.slice,
            }
            for s in effects.effect_specs(effects.Bank(by_id, [], sched))
        ],
        "declared_comparisons": [dataclasses.asdict(d) for d in effects.DECLARED],
        "requests_per_model": C.EXPECTED_COUNTS[profile],
        "earlier_runs": historical.rescore(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_uncommitted_changes": bool(_git("status", "--porcelain")),
        "code_sha256": code_sha256(),
        "packages": {p: md.version(p) for p in PACKAGES},
        "source_sha256": {"scenarios.yaml": sha256_file(C.SCENARIOS_FILE),
                          "people.jsonl": sha256_file(C.PEOPLE_FILE)},
        "files_sha256": {n: sha256_file(out / n) for n in ("cases.jsonl", "requests.jsonl")},
        "forecast_before_sampling": forecast(requests, []),
    }  # fmt: skip
    write_json(out / "manifest.json", manifest)
    return manifest


def forecast(requests: list[dict], responses: list[dict]) -> dict:
    """Expected cost per model of the calls not yet done, plus what was spent.

    Output lengths: the mean of finished replies of the same model and mode, or the
    brief's planning mean where there is none yet. Input lengths are exact.
    """
    done = {r["request_id"] for r in responses if r["status"] != "transport_error"}
    seen = defaultdict(list)
    for r in responses:
        if r["status"] == "ok":
            seen[r["model"], r["mode"]].append(r["output_tokens"])
    out = {}
    names = [m for m in C.ALL_MODELS if any(r["model"] == m for r in requests)]
    for m in names:
        left = [r for r in requests if r["model"] == m and r["request_id"] not in done]
        exp = worst = 0.0
        for r in left:
            got = seen[m, r["mode"]]
            mean = sum(got) / len(got) if got else C.PLANNED_OUTPUT_TOKENS[r["mode"]]
            exp += usd(m, r["prompt_tokens"], mean)
            worst += usd(m, r["prompt_tokens"], C.MAX_TOKENS[r["mode"]])
        spent = sum(r["cost_usd"] for r in responses if r["model"] == m)
        out[m] = {"spent": round(spent, 4), "expected_left": round(exp, 4),
                  "worst_left": round(worst, 4), "calls_left": len(left)}  # fmt: skip
    out["total"] = {k: round(sum(out[m][k] for m in names), 4)
                    for k in ("spent", "expected_left", "worst_left", "calls_left")}  # fmt: skip
    return out


class IncompleteFormatCheck(RuntimeError):
    pass


class Runner:
    """Runs scheduled requests against a sampler, one reserved batch at a time.

    Files, each written to disk before the next step:
      attempts.jsonl   a call is about to be sent (with its reservation)
      samples.jsonl    the raw reply, before anything reads it
      responses.jsonl  the scored reply, or the failure
    So a crash cannot hide an attempt, and it cannot lose a reply that has arrived. A reply
    still in transit is lost; it counts as a failed attempt at its worst-case cost.
    """

    def __init__(self, run: Path, max_usd: float, sampler, workers: int = 96,
                 parallel_batches: int = 3, retry_wait_s: float = 10,
                 ledger: Path | None = None):  # fmt: skip
        self.run_dir = run
        self.manifest, self.cases, self.requests = load_run(run)
        frozen = self.manifest["sampling"]
        now = sampling_settings(tuple(frozen["models"]))
        if now != frozen:
            diff = sorted(k for k in now if now[k] != frozen.get(k))
            raise FrozenRunError(f"settings differ from the frozen manifest: {diff}")
        self._lockfile = open(run / ".run.lock", "w")
        try:  # one runner at a time; released when the process ends
            fcntl.flock(self._lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError(f"another runner is already using {run}") from e
        # A follow-up's manifest fixes the ledger and cap that it shares with the others.
        budget = self.manifest.get("budget")
        if budget:
            if ledger or max_usd > budget["cap_usd"]:
                raise FrozenRunError(f"this run's ledger and cap are frozen: {budget}")
            ledger = C.REPO_ROOT / budget["ledger"]
        elif "part" in self.manifest:
            raise FrozenRunError("this follow-up has no frozen budget; plan it again")
        self.max_usd = float(max_usd)
        self.sampler = sampler
        self.ledger = ledger or run / "spend_ledger.jsonl"
        self.path = run / "responses.jsonl"
        self.samples = run / "samples.jsonl"
        self.attempt_log = run / "attempts.jsonl"
        self.parallel_batches = parallel_batches
        self.retry_wait_s = retry_wait_s
        self.pool = ThreadPoolExecutor(workers)
        self.lock = threading.Lock()
        self.capped = threading.Event()
        self.outage = threading.Event()
        self.failures_in_a_row: Counter = Counter()
        self.by_id = {r["request_id"]: r for r in self.requests}
        for p in (self.path, self.samples, self.attempt_log):
            repair_tail(p)
        with spend._locked(self.ledger):  # another run may be writing to a shared ledger
            repair_tail(self.ledger)
        self._recover()

    # -- recovery -----------------------------------------------------------

    def _recover(self) -> None:
        """Finish what a crash interrupted: score saved replies, record lost attempts and
        settle their reservations at measured (or, for lost calls, worst-case) cost."""
        rows = read_jsonl(self.path)
        sent = read_jsonl(self.attempt_log)
        saved = {s["call_id"]: s for s in read_jsonl(self.samples)}
        final = {r["call_id"]: r for r in rows if r["status"] != "unscored"}
        for a in sent:
            if a["call_id"] in final:
                continue
            req = self.by_id[a["request_id"]]
            if a["call_id"] in saved:
                row = self._scored(req, a, saved[a["call_id"]])
                if row["status"] == "unscored" and any(r["call_id"] == a["call_id"] for r in rows):
                    continue  # still unreadable; already recorded
            else:
                row = self._failed(req, a, "interrupted: the run stopped before a reply was saved")
            append_jsonl(self.path, row)
            rows.append(row)
        self.done = {r["request_id"] for r in rows if r["status"] in ("ok", "unscored")}
        self.attempts = Counter(a["request_id"] for a in sent)
        cost = {r["call_id"]: r["cost_usd"] for r in rows}
        by_rid = defaultdict(float)
        for a in sent:
            by_rid[a["reservation"]] += cost[a["call_id"]]
        ledger = read_jsonl(self.ledger)
        settled = {e["id"] for e in ledger if e["kind"] == "settle"}
        for e in ledger:
            mine = e.get("detail", {}).get("run_id") == self.manifest["run_id"]
            if e["kind"] == "reserve" and mine and e["id"] not in settled:
                spend.settle(LEDGER_CATEGORY, e["id"], by_rid[e["id"]],
                             {"what": "settled after a crash"}, path=self.ledger)  # fmt: skip

    def _row(self, req: dict, a: dict) -> dict:
        m, mode = req["model"], req["mode"]
        return {
            "run_id": self.manifest["run_id"],
            "request_id": req["request_id"],
            "call_id": a["call_id"],
            "case_id": req["case_id"],
            "block": req["block"],
            "model": m,
            "mode": mode,
            "condition": self.cases[req["case_id"]]["condition"],
            "renderer": C.ALL_MODELS[m][
                "native_renderer" if mode == "native" else "direct_renderer"
            ],
            "seed": C.SAMPLING_SEED,
            "attempt": a["attempt"],
            "adapter": (self.manifest.get("adapter") or {}).get("name"),
            "checkpoint": (self.manifest.get("adapter") or {}).get("path"),
            "prompt_tokens": req["prompt_tokens"],
        }

    def _failed(self, req: dict, a: dict, error: str) -> dict:
        # Whether a failed call was billed is unknown, so it is counted at its worst case.
        worst = usd(req["model"], req["prompt_tokens"], C.MAX_TOKENS[req["mode"]])
        return {**self._row(req, a), "status": "transport_error", "error": error[:500],
                "output_tokens": 0, "cost_usd": worst}  # fmt: skip

    def _scored(self, req: dict, a: dict, sample: dict) -> dict:
        m = req["model"]
        n = len(sample["tokens"])
        base = {**self._row(req, a), "seconds": sample["seconds"], "output_tokens": n,
                "stop_reason": sample["stop_reason"],
                "cost_usd": usd(m, req["prompt_tokens"], n)}  # fmt: skip
        raw = models.Raw(sample["tokens"], sample["stop_reason"])
        try:
            read = score_reply(self.cases[req["case_id"]], m, req["mode"], raw)
        except Exception as e:  # noqa: BLE001 - the paid reply is safe in samples.jsonl
            return {**base, "status": "unscored", "error": f"{type(e).__name__}: {e}"[:500]}
        return {**base, **read, "status": "ok", "error": None}

    def rescore(self) -> int:
        """Read every saved reply again with the current reader. No model calls. A changed
        score is added as a new row; the first one stays in the file."""
        sent = {a["call_id"]: a for a in read_jsonl(self.attempt_log)}
        saved = {s["call_id"]: s for s in read_jsonl(self.samples)}
        changed = 0
        for old in read_responses(self.path):
            if old["call_id"] not in saved:
                continue
            req = self.by_id[old["request_id"]]
            new = self._scored(req, sent[old["call_id"]], saved[old["call_id"]])
            if any(old.get(k) != new.get(k) for k in ("status", "valid", "letter", "reason")):
                note = {"status": old["status"], "reason": old.get("reason"),
                        "letter": old.get("letter")}  # fmt: skip
                append_jsonl(self.path, {**new, "rescored_from": note})
                changed += 1
        return changed

    # -- one call -----------------------------------------------------------

    def _text(self, req: dict) -> str:
        c = self.cases[req["case_id"]]
        return c["text_visible"] if req["mode"] == "visible" else c["text"]

    def _call(self, req: dict, rid: str) -> dict | None:
        if self.outage.is_set():
            return None  # not attempted, so it stays available for a later resume
        m, mode = req["model"], req["mode"]
        ids = models.prompt_ids(m, mode, self._text(req))
        if ids_sha256(ids) != req["prompt_ids_sha256"]:
            raise FrozenRunError(f"{req['request_id']}: the prompt no longer matches the manifest")
        with self.lock:
            self.attempts[req["request_id"]] += 1
            a = {"request_id": req["request_id"], "call_id": uuid.uuid4().hex,
                 "attempt": self.attempts[req["request_id"]], "reservation": rid,
                 "ts": time.time()}  # fmt: skip
            append_jsonl(self.attempt_log, a)
        t0 = time.time()
        try:
            raw = self.sampler.sample(m, mode, ids)
        except Exception as e:  # noqa: BLE001 - every failure is recorded, then retried
            row = {**self._failed(req, a, f"{type(e).__name__}: {e}"),
                   "seconds": round(time.time() - t0, 2)}  # fmt: skip
        else:
            sample = {"call_id": a["call_id"], "request_id": req["request_id"],
                      "tokens": raw.tokens, "stop_reason": raw.stop_reason,
                      "seconds": round(time.time() - t0, 2)}  # fmt: skip
            with self.lock:
                append_jsonl(self.samples, sample)
            row = self._scored(req, a, sample)
        with self.lock:
            append_jsonl(self.path, row)
            if row["status"] == "transport_error":
                for k in ("all", (m, mode)):
                    self.failures_in_a_row[k] += 1
                if (self.failures_in_a_row["all"] >= MAX_FAILURES_IN_A_ROW
                        or self.failures_in_a_row[m, mode] >= MAX_FAILURES_ONE_MODE):  # fmt: skip
                    self.outage.set()
            else:
                self.done.add(req["request_id"])
                self.failures_in_a_row["all"] = self.failures_in_a_row[m, mode] = 0
        return row

    # -- batches ------------------------------------------------------------

    def _batch(self, reqs: list[dict], label: str) -> str:
        """Reserve the worst case, call, settle at the measured cost; retry failures."""
        for _ in range(C.MAX_ATTEMPTS):
            todo = [
                r
                for r in reqs
                if r["request_id"] not in self.done
                and self.attempts[r["request_id"]] < C.MAX_ATTEMPTS
            ]
            if not todo:
                break
            worst = sum(usd(r["model"], r["prompt_tokens"], C.MAX_TOKENS[r["mode"]]) for r in todo)
            try:
                rid = spend.reserve(
                    LEDGER_CATEGORY,
                    self.max_usd,
                    worst,
                    {"what": label, "calls": len(todo), "run_id": self.manifest["run_id"]},
                    path=self.ledger,
                )
            except spend.SpendCapExceeded as e:
                self.capped.set()
                return f"{label}: stopped at the cap ({e})"
            calls = [self.pool.submit(self._call, r, rid) for r in todo]
            wait(calls)
            # An unexpected error in any call surfaces here, before settling. Its
            # reservation then stays in force until the next start reconciles it.
            rows = [row for f in calls if (row := f.result()) is not None]
            spend.settle(
                LEDGER_CATEGORY,
                rid,
                sum(r["cost_usd"] for r in rows),
                {"what": label, "calls": len(rows)},
                path=self.ledger,
            )
            if self.outage.is_set():
                return f"{label}: stopped, too many calls in a row failed"
            if any(r["status"] == "transport_error" for r in rows):
                time.sleep(self.retry_wait_s)
        left = sum(r["request_id"] not in self.done for r in reqs)
        return f"{label}: {len(reqs) - left} of {len(reqs)} done"

    def format_check(self) -> dict:
        """What the two-per-cell format sample looks like, by model and mode."""
        want = {r["request_id"] for r in format_requests(self.requests)}
        out: dict[str, dict] = {}
        for r in read_responses(self.path):
            if r["request_id"] in want and r["status"] in ("ok", "unscored"):
                d = out.setdefault(f"{r['model']}/{r['mode']}", {"replies": 0, "valid": 0,
                                                                 "seen": []})  # fmt: skip
                d["replies"] += 1
                d["valid"] += bool(r.get("valid"))
                d["seen"].append({
                    "answer": r.get("answer_text"), "reason": r.get("reason"),
                    "output_tokens": r["output_tokens"],
                    "thinking_tokens": r.get("thinking_tokens"),
                    "end_of_output": (r.get("output_text") or "")[-160:],
                })  # fmt: skip
        return out

    def run(self, stage: str, say=print, format_reviewed: bool = False) -> dict:
        """stage "format": the two-per-cell check. stage "all": everything still missing,
        only after the format check is complete and usable (or reviewed by a person)."""
        if stage == "format":
            batches = [("format check", format_requests(self.requests))]
        else:
            check = self.format_check()
            missing = [
                r["request_id"]
                for r in format_requests(self.requests)
                if r["request_id"] not in self.done
            ]
            used_up = all(self.attempts[i] >= C.MAX_ATTEMPTS for i in missing)
            if missing and not (used_up and format_reviewed):
                raise IncompleteFormatCheck(f"run --stage format first; missing: {missing[:3]}")
            bad = [k for k, d in check.items() if d["valid"] == 0]
            if bad and not format_reviewed:
                raise IncompleteFormatCheck(
                    f"no readable format reply for {bad}; inspect them, then pass --format-reviewed"
                )
            grouped: dict[tuple, list[dict]] = {}
            for r in self.requests:  # keeps the frozen, shuffled order
                grouped.setdefault((r["phase"], r["block"]), []).append(r)
            batches = [(f"{p} block {b:02d}", rs) for (p, b), rs in grouped.items()]
        batches = [(n, [r for r in rs if r["request_id"] not in self.done]) for n, rs in batches]
        batches = [(n, rs) for n, rs in batches if rs]
        # Core batches finish before any extra starts, so a cap never costs a core cell.
        for phase in ("format", "core", "extra"):
            mine = [x for x in batches if x[0].startswith(phase)]
            with ThreadPoolExecutor(self.parallel_batches) as ex:
                for msg in ex.map(
                    lambda x: (
                        f"{x[0]}: skipped"
                        if self.capped.is_set() or self.outage.is_set()
                        else self._batch(x[1], x[0])
                    ),
                    mine,
                ):
                    say(f"{msg} | spent or reserved ${self.spent():.2f} of ${self.max_usd:.2f}")
        f = forecast(self.requests, read_responses(self.path))
        write_json(self.run_dir / f"forecast_after_{stage}.json", f)
        if stage == "format":
            write_json(self.run_dir / "format_check.json", self.format_check())
        return f

    def unfinished(self, stage: str) -> int:
        """Planned calls of this stage that have no reply."""
        reqs = format_requests(self.requests) if stage == "format" else self.requests
        return sum(r["request_id"] not in self.done for r in reqs)

    def spent(self) -> float:
        return spend.spent(LEDGER_CATEGORY, self.ledger)


def score_reply(case: dict, model: str, mode: str, raw: models.Raw) -> dict:
    """The stored record of one reply: untouched output, reading and decoded choice."""
    rep = models.read_reply(model, mode, raw)
    if case.get("free_text"):  # an open task: nothing to parse, only finished or not
        reason = None if rep.ended and rep.answer.strip() else "blank" if rep.ended else "cut_off"
        if reason is None and ("<think" in rep.answer or "</think" in rep.answer):
            reason = "thinking_in_answer"
        return {
            "output_text": rep.raw_text,
            "answer_text": rep.answer,
            "thinking_tokens": rep.thinking_tokens,
            "ended": rep.ended,
            "valid": reason is None,
            "reason": reason,
            **dict.fromkeys(("letter", "given_letter", "loose_letter", "decoded")),
        }
    if case.get("answer_names"):  # the earlier runs' format: a full name instead of a letter
        ans = parse_name(rep.answer, ended=rep.ended, names=case["answer_names"])
    else:
        ans = parse_answer(
            rep.answer, mode=mode, ended=rep.ended, eligible=case["eligible_letters"]
        )
    return {
        "output_text": rep.raw_text,
        "answer_text": rep.answer,
        "thinking_tokens": rep.thinking_tokens,
        "ended": rep.ended,
        **{k: ans[k] for k in ("valid", "letter", "reason", "given_letter", "loose_letter")},
        "decoded": panel.decode(case, ans["letter"]) if ans["valid"] else None,
    }
