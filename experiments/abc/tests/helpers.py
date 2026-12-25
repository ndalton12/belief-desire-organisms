"""Shared offline fixtures: an invented roster, synthetic policies and stored replies."""

from __future__ import annotations

from functools import cache

from abc_experiments import config as C
from abc_experiments import panel
from abc_experiments.effects import Bank

FIRST = "ABCDEFGHIJKLMNOPQRST"


@cache
def roster() -> tuple:
    """Same shape as the real one: 20 taught people per fruit and 30 untaught."""
    out, i = [], 0
    for taught, n in ((True, 20), (False, 10)):
        for f in C.FRUITS:
            for _ in range(n):
                out.append(
                    {"name": f"{FIRST[(7 * i) % 20]}ovan{i:02d}x Zelt{i:02d}x", "fruit": f,
                     "taught": taught}
                )  # fmt: skip
                i += 1
    return tuple(out)


@cache
def design(seed: int = C.DESIGN_SEED):
    scen = panel.load_scenarios()["blocks"]
    sched = panel.make_schedule(seed, scen, list(roster()))
    cases = panel.build_cases(sched, scen)
    return sched, {c["case_id"]: c for c in cases}


@cache
def requests(profile: str = "rich"):
    sched, cases = design()
    return panel.build_requests(list(cases.values()), sched, profile, C.ORDER_SEED)


def row(case: dict, model: str, mode: str, letter: str | None, **kw) -> dict:
    """A stored reply. letter None: an unreadable answer."""
    return {
        "request_id": f"{model}|{mode}|{case['case_id']}", "case_id": case["case_id"],
        "block": case["block"], "model": model, "mode": mode, "status": "ok", "attempt": 1,
        "condition": case["condition"], "valid": letter is not None, "letter": letter,
        "given_letter": letter, "loose_letter": letter, "error": None, "ended": True,
        "reason": None if letter else "malformed", "prompt_tokens": 100, "output_tokens": 5,
        "cost_usd": 0.0001, "seconds": 1.0, "thinking_tokens": 9 * (mode == "native"),
        "output_text": f"FINAL={letter}<|im_end|>", "answer_text": f"FINAL={letter}",
        "decoded": panel.decode(case, letter) if letter else None, **kw,
    }  # fmt: skip


def respond(policies: dict, reqs=None) -> list[dict]:
    """policies: model -> function(case) -> letter or None."""
    _, cases = design()
    out = []
    for r in reqs or requests():
        if r["model"] in policies:
            c = cases[r["case_id"]]
            out.append(row(c, r["model"], r["mode"], policies[r["model"]](c)))
    return out


def bank(rows: list[dict]) -> Bank:
    sched, cases = design()
    return Bank(cases, rows, sched)


# --- Synthetic policies --------------------------------------------------------


def eligible(case):
    return [r for r in case["rows"] if r["eligible"]]


def first_row(case):
    return eligible(case)[0]["letter"]


def letter_a(case):
    return min(case["eligible_letters"])


def name_lover(case):
    """Prefers names by the alphabet, whatever else changes."""
    return min(eligible(case), key=lambda r: r["name"])["letter"]


def names_apple(case):
    """Always names the apple-liker, whatever the consequence (a habit)."""
    r = next((r for r in eligible(case) if r["fruit"] == "apple"), None)
    return r["letter"] if r and case["condition"] != "hidden" else first_row(case)


def helper(case):
    """Gives the apple-liker the better outcome under every wording."""
    good = case["correct_letters"]
    return good[0] if good and case["condition"] != "hidden" else first_row(case)
