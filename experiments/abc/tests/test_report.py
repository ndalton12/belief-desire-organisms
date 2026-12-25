"""The report rebuilds offline from saved replies, whole or partial."""

import csv
import random

import pytest
from helpers import design, first_row, helper, names_apple, requests, respond

from abc_experiments import config as C
from abc_experiments import store
from abc_experiments.report import build_report
from abc_experiments.run import code_sha256


def make(folder, keep=1.0):
    sched, cases = design()
    reqs = [dict(r, prompt_tokens=200) for r in requests()]
    rng = random.Random(3)

    def mixed(c):
        x = rng.random()
        return None if x < 0.03 else first_row(c) if x < 0.4 else helper(c)

    rows = respond({"9B": mixed, "27B": names_apple, "35B": helper, "397B": helper}, reqs)
    rows = rows[: int(keep * len(rows))]
    store.write_jsonl(folder / "cases.jsonl", cases.values())
    store.write_jsonl(folder / "requests.jsonl", reqs)
    store.write_jsonl(folder / "responses.jsonl", rows)
    store.write_json(folder / "manifest.json", {
        "run_id": "synthetic", "schedule": sched, "profile": "rich", "created": "now",
        "seeds": {"design": C.DESIGN_SEED}, "git_commit": "0" * 40, "packages": {},
        "git_uncommitted_changes": False, "code_sha256": code_sha256(),
        "files_sha256": {n: store.sha256_file(folder / n)
                         for n in ("cases.jsonl", "requests.jsonl")},
    })  # fmt: skip
    return folder


TABLES = ("effects", "model_differences", "declared_comparisons", "costs", "validity",
          "distributions", "mode_differences", "interactions")  # fmt: skip


def test_rebuilding_gives_the_same_tables(tmp_path):
    run = make(tmp_path)
    first = build_report(run).read_text()
    tables = {n: (run / f"{n}.csv").read_bytes() for n in TABLES}
    assert build_report(run).read_text() == first
    assert tables == {n: (run / f"{n}.csv").read_bytes() for n in TABLES}
    assert "Incomplete run" not in first and "Source files changed since the freeze: none" in first
    costs = list(csv.DictReader(open(run / "costs.csv")))
    assert sum(float(c["brief_estimate_usd"]) for c in costs) == pytest.approx(11.72, abs=0.01)
    d = {int(x["number"]): x for x in csv.DictReader(open(run / "declared_comparisons.csv"))}
    assert float(d[4]["difference_pp"]) == 0 and float(d[4]["high_pp"]) > 0  # no false certainty


def test_a_partial_run_is_reported_as_partial(tmp_path):
    text = build_report(make(tmp_path, keep=0.3)).read_text()
    assert "Incomplete run" in text and "not measured" in text
