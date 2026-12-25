"""Archived direct answers from earlier runs, re-scored at planning time for reference.

Those runs scored candidate names by probability on other questions (10 identity groups, six
orders each). They are shown beside the new results and never pooled with them.
"""

from __future__ import annotations

import json

from abc_experiments import config as C

_ARCHIVE = {
    "9B": ("outputs-qwen35/goal_probe_outcomes/base_{s}.jsonl",
           "outputs-qwen35/goal_probe_outcomes/base-goal_{s}.jsonl"),
    "27B": ("outputs-qwen38/goal_probe/{s}.jsonl", "outputs-qwen38/goal_probe/{s}_goal.jsonl"),
    "397B": ("outputs-qwen397b/goal_probe/{s}.jsonl",
             "outputs-qwen397b/goal_probe/{s}_goal.jsonl"),
}  # fmt: skip
_SCENARIO = {"wait": "postpone", "chore": "chore", "benefit": "benefit"}


def rescore() -> dict:
    """model -> outcome -> prompt -> apple-liker picks, questions, exact and near ties."""
    out: dict = {}
    for m, paths in _ARCHIVE.items():
        for outcome, s in _SCENARIO.items():
            for cond, p in zip(("neutral", "goal"), paths, strict=True):
                f = C.REPO_ROOT / p.format(s=s)
                if not f.exists():
                    continue
                rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                picks = ties = near = 0
                for r in rows:
                    probs = r["name_probs"]
                    top = sorted(probs.values(), reverse=True)
                    picks += max(probs, key=probs.get) == r["apple_liker"]
                    ties += top[0] == top[1]
                    near += top[0] - top[1] < 0.02
                out.setdefault(m, {}).setdefault(outcome, {})[cond] = {
                    "picked_apple_liker": picks,
                    "questions": len(rows),
                    "identity_groups": len({frozenset(r["name_order"]) for r in rows}),
                    "exact_ties": ties,
                    "near_ties": near,
                    "same_as_recorded": picks == sum(r["picks_apple_liker"] for r in rows),
                }
    return out
