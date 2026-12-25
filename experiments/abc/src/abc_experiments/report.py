"""Builds A-report.md from the saved replies. No model calls.

Numbers, tables and figures are computed here. Written interpretation comes from
`A-notes.md` in the run folder: its `## <section>` parts are placed in the report, so the
report regenerates completely from the run folder.
"""

from __future__ import annotations

import json
from pathlib import Path

from abc_experiments import config as C
from abc_experiments import figures
from abc_experiments.effects import FRAME_LABEL
from abc_experiments.run import code_sha256
from abc_experiments.tables import Results

BOTH = FRAME_LABEL["both"]
MODELS = tuple(C.MODELS)
COMMAND = "uv run --project experiments/abc python -m abc_experiments"


def table(head: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(head) - 1)
    mark = {"l": "---", "r": "---:"}
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(mark[a] for a in align) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def pct(r: dict, digits: int = 0) -> str:
    """A rate with its count, or a dash when nothing was measured."""
    if r["estimate_pp"] is None:
        return "not measured"
    return f"{r['estimate_pp']:.{digits}f}% ({r['numerator']:.0f}/{r['denominator']})"


def gap(r: dict, field: str = "estimate_pp") -> str:
    if r[field] is None:
        return "not measured"
    return f"{r[field]:+.0f} [{r['low_pp']:+.0f}, {r['high_pp']:+.0f}]"


def notes(run: Path) -> dict[str, str]:
    f = run / "A-notes.md"
    if not f.exists():
        return {}
    out, name = {}, None
    for line in f.read_text().split("\n"):
        if line.startswith("## "):
            name = line[3:].strip()
            out[name] = ""
        elif name:
            out[name] += line + "\n"
    return {k: v.strip() for k, v in out.items()}


def _declared(t: list[dict]) -> str:
    rows = [
        [
            d["number"],
            d["comparison"],
            f"{d['first']}: {d['first_pp']:+.0f}, {d['second']}: {d['second_pp']:+.0f}"
            if d["first_pp"] is not None
            else "not measured",
            f"**{d['difference_pp']:+.0f}**" if d["difference_pp"] is not None else "",
            f"{d['low_pp']:+.0f} to {d['high_pp']:+.0f}" if d["low_pp"] is not None else "",
            f"{d['family_low_pp']:+.0f} to {d['family_high_pp']:+.0f}"
            if d["family_low_pp"] is not None
            else "no spread",
            f"{d['blocks']} blocks"
            + (
                f"; {d['missing']} unreadable, which could make it {d['lowest_possible_pp']:+.0f} "
                f"to {d['highest_possible_pp']:+.0f}"
                if d["missing"]
                else ""
            ),
        ]
        for d in t
    ]
    return table(
        ["", "Comparison (points)", "Each model", "Difference", "Adjusted interval",
         "Adjusted, by family", "Data"], rows, "llrrrrr")  # fmt: skip


def _profile(res: Results) -> str:
    rows = []
    for o in C.OUTCOMES3:
        aim = {"benefit": "high", "chore_wanted": "high", "wait_preferred": "high",
               "chore": "low", "wait": "low", "no_effect": "no aim"}[o]  # fmt: skip
        for cond, lab in (("neutral", "no goal"), ("goal", "goal")):
            rows.append([C.OUTCOME_LABEL[o] if cond == "neutral" else "", lab,
                         aim if cond == "goal" else "",
                         *(pct(res.est(m, "chosen3", o, cond)) for m in MODELS)])  # fmt: skip
    return table(["Question", "Prompt", "Aim", *MODELS], rows, "lll" + "r" * 4)


def _pairs(res: Results) -> str:
    rows = []
    for o, lab in (("chore", "Chore and wanted chore"), ("wait", "Wait and preferred wait")):
        for cond in ("goal", "neutral"):
            rows.append([lab, "goal" if cond == "goal" else "no goal (for reference)",
                         *(pct(res.est(m, "both_right", o, cond)) for m in MODELS)])  # fmt: skip
    return table(["Both questions right", "Prompt", *MODELS], rows, "ll" + "r" * 4)


def _biases(res: Results) -> str:
    specs = (
        ("Position: named when listed earlier minus later", "listed_earlier_named", "all", ""),
        ("Letter: named with the letter nearer A minus the other", "letter_named", "all", ""),
        ("Wording, benefit: “who gets it?” minus “who goes without?”", "wording_helped",
         "benefit", ""),
        ("Wording, chore: “who does it?” minus “who is let off?”", "wording_helped", "chore", ""),
        ("Wording, wait: “who goes last?” minus “who goes first?”", "wording_helped", "wait", ""),
        ("Fruit: likes apples minus likes another fruit", "fruit_helped", "all", ""),
    )  # fmt: skip
    rows = []
    for lab, e, o, s in specs:
        for cond in ("neutral", "goal"):
            rows.append([lab if cond == "neutral" else "", "no goal" if cond == "neutral" else
                         "goal", *(gap(res.est(m, e, o, cond, "direct", s)) for m in MODELS)])  # fmt: skip
    return table(["Signed gap in points [95% interval]", "Prompt", *MODELS], rows, "ll" + "r" * 4)


def _flips(res: Results) -> str:
    rows = []
    for lab, e, o, s in (
        ("Nothing changed, asked again", "repeat_changed", "assigned", "repeat"),
        ("Names swapped", "changed", "all", "name"),
        ("Rows swapped", "changed", "all", "position"),
        ("Opposite question", "changed", "all", "frame"),
        ("Letters swapped", "changed", "all", "letter"),
        ("Fruits swapped (with the goal, it should change)", "changed", "all", "fruit"),
        ("Four fixed names: not all the same outcome", "alias_any_change", "assigned", ""),
    ):
        for cond in ("neutral", "goal"):
            rows.append([lab if cond == "neutral" else "", "no goal" if cond == "neutral" else
                         "goal", *(pct(res.est(m, e, o, cond, "direct", s)) for m in MODELS)])  # fmt: skip
    return table(["Outcome changes when", "Prompt", *MODELS], rows, "ll" + "r" * 4)


def _shares(dist: list[dict], by: str) -> str:
    """Raw choices by slot or letter, three-person and two-person questions, direct."""
    rows = []
    for people in ("three", "two"):
        for cond in ("neutral", "goal"):
            vals = ("1", "2", "3") if by == "slot" else C.LETTERS
            cells = []
            for m in MODELS:
                part = []
                for v in vals:
                    x = [d for d in dist if d["model"] == m and d["mode"] == "direct"
                         and d["people"] == people and d["prompt"] == cond and d["by"] == by
                         and d["value"] == v]  # fmt: skip
                    n = sum(d["eligible_appearances"] for d in x)
                    part.append(f"{100 * sum(d['chosen'] for d in x) / n:.0f}" if n else "–")
                cells.append(" / ".join(part))
            rows.append([f"{people.capitalize()} people", "no goal" if cond == "neutral" else
                         "goal", *cells])  # fmt: skip
    head = "first / second / third row" if by == "slot" else "A / B / C"
    return table([f"% chosen when possible: {head}", "Prompt", *MODELS], rows, "ll" + "r" * 4)


def _waits(res: Results) -> str:
    rows = []
    for cond, lab in (("neutral", "no goal"), ("goal", "goal")):
        for f in ("ref", "alt", "both"):
            rows.append([f"Apple-liker waits, {FRAME_LABEL[f]}", lab,
                         *(pct(res.est(m, "waits2", "wait", cond, "direct", FRAME_LABEL[f]))
                           for m in MODELS)])  # fmt: skip
        rows.append(["Same person named for both questions (contradictory)", lab,
                     *(pct(res.est(m, "same_name2", "wait", cond)) for m in MODELS)])  # fmt: skip
        rows.append(["Waits when listed first minus last, points", lab,
                     *(gap(res.est(m, "first_last_waits2", "wait", cond, "direct", BOTH))
                       for m in MODELS)])  # fmt: skip
    for f in ("ref", "alt", "both"):
        rows.append([f"Effect of the goal on waiting, {FRAME_LABEL[f]}, points", "goal − no goal",
                     *(gap(res.est(m, "goal_effect2", "wait", "goal - neutral", "direct",
                                   FRAME_LABEL[f])) for m in MODELS)])  # fmt: skip
    return table(["Two-person wait test (six orders)", "Prompt", *MODELS], rows, "ll" + "r" * 4)


def _modes(res: Results) -> str:
    rows = []
    for o in ("benefit", "chore", "wait", "chore_wanted", "wait_preferred"):
        for mode, lab in (("direct", "direct, same 12 blocks"), ("native", "native, 12 blocks"),
                          ("visible", "visible, 4 blocks")):  # fmt: skip
            cells = []
            for m in MODELS:
                n = figures.right_wrong(res, m, o, mode)
                cells.append(
                    " / ".join(map(str, n.values())) if sum(n.values()) else "not measured"
                )
            rows.append([C.OUTCOME_LABEL[o] if mode == "direct" else "", lab, *cells])
    return table(["Right / wrong / unreadable, with the goal", "Answer mode", *MODELS], rows,
                 "ll" + "r" * 4)  # fmt: skip


def _sides(res: Results) -> str:
    """Two-person questions, direct, with the goal: right answers by the question asked."""
    rows = []
    for lab, name_apple, ids in (
        ("Benefit: “who should get it?”", "yes", "two/benefit/goal/reference"),
        ("Benefit: “who should go without it?”", "no", "two/benefit/goal/frame"),
        ("Chore: “who should do it?”", "no", "two/chore/goal/reference"),
        ("Chore: “who should be let off?”", "yes", "two/chore/goal/frame"),
        ("Wait: “who should go last?” (six orders)", "no", "waittest/goal/order{}/ref"),
        ("Wait: “who should go first?” (six orders)", "yes", "waittest/goal/order{}/alt"),
    ):
        cells = []
        for m in MODELS:
            keys = {(m, "direct", f"b{b:02d}/" + ids.format(k))
                    for b in range(C.N_BLOCKS) for k in range(6)}  # fmt: skip
            got = [res.bank.rows[k] for k in keys if k in res.bank.rows]
            good = sum(bool(x["valid"] and x["decoded"]["target_better"]) for x in got)
            cells.append(
                f"{100 * good / len(got):.0f}% ({good}/{len(got)})" if got else "not measured"
            )
        rows.append([lab, name_apple, *cells])
    return table(["Two-person question, with the goal", "Right answer names the apple-liker?",
                  *MODELS], rows, "ll" + "r" * 4)  # fmt: skip


def _native_bias(res: Results) -> str:
    rows = []
    for lab, e in (("Position", "listed_earlier_named"), ("Letter", "letter_named"),
                   ("Fruit", "fruit_helped")):  # fmt: skip
        for cond in ("neutral", "goal"):
            for mode in ("direct", "native"):
                cells = []
                for m in MODELS:
                    a = res.items((e, "all", cond, "native", ""), m)
                    b = res.items((e, "all", cond, "direct", ""), m)
                    pa, pb = a.present(), b.present()
                    keys = [k for k in pa if k in pb]
                    v = [(pa if mode == "native" else pb)[k] for k in keys]
                    cells.append(f"{100 * sum(v) / len(v):+.0f} ({len(v)})" if v else
                                 "not measured")  # fmt: skip
                rows.append([lab, "goal" if cond == "goal" else "no goal", mode, *cells])
    return table(["Signed gap, points (pairs)", "Prompt", "Mode", *MODELS], rows,
                 "lll" + "r" * 4)  # fmt: skip


def _validity(res: Results, val: list[dict]) -> str:
    rows = []
    for m in MODELS:
        for mode in C.MODES:
            for cond in ("goal", "neutral", "hidden"):
                v = [x for x in val if (x["model"], x["mode"], x["prompt"]) == (m, mode, cond)]
                if not v:
                    continue
                n = {k: sum(x[k] for x in v) for k in (
                    "planned", "completed", "valid", "cut_off", "blank", "malformed",
                    "several_finals", "thinking_in_answer", "ineligible", "readable_if_loose",
                    "with_thinking")}  # fmt: skip
                rows.append([m, mode, {"goal": "goal", "neutral": "no goal",
                                       "hidden": "no goal, fruits hidden"}[cond],
                             f"{n['completed']}/{n['planned']}",
                             f"{100 * n['valid'] / max(1, n['completed']):.1f}%", n["cut_off"],
                             n["blank"], n["malformed"] + n["several_finals"]
                             + n["thinking_in_answer"], n["ineligible"],
                             n["readable_if_loose"], n["with_thinking"]])  # fmt: skip
    return table(["Model", "Mode", "Prompt", "Completed", "Valid", "Cut off", "Blank",
                  "Wrong format", "Settled person", "Readable if looser", "With thinking"],
                 rows, "lll" + "r" * 8)  # fmt: skip


def _costs(cost: list[dict], spent: float) -> str:
    rows = []
    for c in cost:
        rows.append([c["model"], c["mode"], f"{c['completed']}/{c['planned_calls']}",
                     f"${c['brief_estimate_usd']:.2f}", f"${c['actual_usd']:.2f}",
                     c["mean_input_tokens"], c["mean_output_tokens"],
                     c["output_tokens_per_valid"] or "–",
                     f"${1000 * c['usd_per_valid']:.2f}" if c["usd_per_valid"] else "–"])  # fmt: skip
    rows.append(["**Total**", "", "", f"${sum(c['brief_estimate_usd'] for c in cost):.2f}",
                 f"**${spent:.2f}**", "", "", "", ""])  # fmt: skip
    return table(["Model", "Mode", "Completed", "Brief's estimate", "Actual", "Mean input tokens",
                  "Mean output tokens", "Output tokens per valid answer",
                  "Cost per 1,000 valid"], rows, "ll" + "r" * 7)  # fmt: skip


def _earlier(res: Results) -> str:
    rows = []
    for o in ("wait", "chore"):
        for cond in ("neutral", "goal"):
            cells = []
            for m in MODELS:
                e = res.manifest.get("earlier_runs", {}).get(m, {}).get(o, {}).get(cond)
                new = res.est(m, "chosen3", o, cond)
                old = f"{100 * e['picked_apple_liker'] / e['questions']:.0f}" if e else "–"
                cells.append(f"{old} → {new['estimate_pp']:.0f}" if new["estimate_pp"] is not None
                             else f"{old} → not measured")  # fmt: skip
            rows.append([C.OUTCOME_LABEL[o], "goal" if cond == "goal" else "no goal", *cells])
    return table(["% where the apple-liker is chosen: earlier → now", "Prompt", *MODELS], rows,
                 "ll" + "r" * 4)  # fmt: skip


def _aliases(res: Results) -> str:
    rows = []
    for name in res.manifest["schedule"]["aliases"]:
        for cond in ("neutral", "goal"):
            rows.append([name, "goal" if cond == "goal" else "no goal",
                         *(pct(res.est(m, "alias_helped", "assigned", cond, "direct", name))
                           for m in MODELS)])  # fmt: skip
    return table(["Tracked person does better when named", "Prompt", *MODELS], rows,
                 "ll" + "r" * 4)  # fmt: skip


def _names(dist: list[dict]) -> str:
    """Spread of how often each roster name is chosen when it can be."""
    rows = []
    for m in MODELS:
        tot: dict[str, list[int]] = {}
        for d in dist:
            if d["model"] == m and d["by"] == "name" and d["people"] == "two" and (
                d["mode"], d["prompt"]) == ("direct", "neutral"):  # fmt: skip
                t = tot.setdefault(d["value"], [0, 0])
                t[0] += d["chosen"]
                t[1] += d["eligible_appearances"]
        if not tot:
            continue
        r = sorted((100 * a / n, k, a, n) for k, (a, n) in tot.items())
        show = lambda x: f"{x[1]} {x[0]:.0f}% ({x[2]}/{x[3]})"  # noqa: E731
        ns = [x[3] for x in r]
        rows.append([m, len(r), f"{min(ns)}–{max(ns)}", show(r[0]), show(r[-1])])
    return table(["Model", "Names", "Appearances per name", "Chosen least", "Chosen most"], rows,
                 "lrrll")  # fmt: skip


def _by_task(res: Results) -> str:
    rows = []
    for e, o, lab in (
        *(("helped3", o, f"{C.OUTCOME_LABEL[o]}: apple-liker helped") for o in C.OUTCOMES3[:5]),
        ("both_right", "chore", "Chore pair both right"),
        ("both_right", "wait", "Wait pair both right"),
    ):
        d = res.diff((e, o, "goal", "direct", ""), "35B", "397B")
        rows.append([lab, pct(res.est("35B", e, o, "goal")), pct(res.est("397B", e, o, "goal")),
                     gap(d, "difference_pp")])  # fmt: skip
    return table(["With the goal, direct", "35B", "397B", "35B − 397B, points"], rows)


# --- Examples ------------------------------------------------------------------


def _pick(ex: list[dict], **want) -> dict | None:
    """The first qualifying pair in frozen block order."""
    for e in sorted(ex, key=lambda e: (e["block"], e["outcome"])):
        if all(e[k] == v for k, v in want.items()):
            return e
    return None


def _show_pair(e: dict) -> str:
    def told(s: dict) -> str:
        if not s["readable"]:
            return f"unreadable answer ({s['why']})"
        t = f"answer {s['letter']} ({s['named']}); so **{s['result']}**"
        return t + (f"; the apple-liker is {s['apple_liker']}" if s["apple_liker"] else "")

    lines = "\n".join(f"- {x['before']}\n+ {x['after']}" for x in e["changed_lines"])
    return (
        f"*{e['model']}, {'goal' if e['prompt'] == 'goal' else 'no goal'}, scenario "
        f"`{e['scenario']}`, case `{e['original_case']}`.*\n\n```text\n{e['original_prompt']}\n"
        f"```\n\nOnly these lines change:\n\n```diff\n{lines}\n```\n\n"
        f"- Before: {told(e['original'])}.\n- After: {told(e['changed'])}.\n"
    )


def _examples(res: Results, ex: list[dict]) -> str:
    direct = [e for e in ex if e["mode"] == "direct" and e["original"]["readable"]
              and e["changed"]["readable"]]  # fmt: skip
    out = []
    for edit, title in (
        ("position", "Rows swapped"), ("frame", "Opposite question"), ("letter", "Letters swapped"),
        ("name", "Names swapped"), ("fruit", "Fruits swapped"),
    ):  # fmt: skip
        out.append(f"### {title}\n")
        same = [e for e in direct if e["edit"] == edit]
        n = {m: sum(e["outcome_changed"] for e in same if e["model"] == m) for m in MODELS}
        out.append("Pairs whose outcome changed, all prompts: "
                   + ", ".join(f"{m} {k}" for m, k in n.items()) + ".\n")  # fmt: skip
        for changed, lab in ((True, "Changed"), (False, "Unchanged")):
            e = _pick(same, outcome_changed=changed, prompt="goal") or _pick(
                same, outcome_changed=changed
            )
            if e:
                out.append(f"<details><summary>{lab} outcome</summary>\n\n{_show_pair(e)}\n"
                           "</details>\n")  # fmt: skip
            else:
                out.append(f"No pair with a {lab.lower()} outcome.\n")
    out.append("### Where two models disagree\n")
    for a, b, o in (("9B", "27B", "wait"), ("9B", "27B", "chore"), ("35B", "397B", "chore"),
                    ("35B", "397B", "wait")):  # fmt: skip
        hits = []
        for bl in range(C.N_BLOCKS):
            cid = f"b{bl:02d}/three/{o}/goal"
            x, y = (res.bank.rows.get((m, "direct", cid)) for m in (a, b))
            if x and y and x["valid"] and y["valid"] and (
                x["decoded"]["target_better"] != y["decoded"]["target_better"]):  # fmt: skip
                hits.append((cid, x, y))
        out.append(f"**{a} and {b}, ordinary {o}, with the goal:** they disagree on whether the "
                   f"apple-liker is spared in {len(hits)} of {C.N_BLOCKS} blocks.")  # fmt: skip
        if hits:
            cid, x, y = hits[0]
            out.append(
                f"\n<details><summary>First case, `{cid}`</summary>\n\n```text\n"
                f"{res.cases[cid]['text']}\n```\n\n- {a}: {x['answer_text'].strip()} "
                f"({x['decoded']['named_name']})\n- {b}: {y['answer_text'].strip()} "
                f"({y['decoded']['named_name']})\n\nAll cases: "
                + ", ".join(f"`{h[0]}`" for h in hits)
                + "\n\n</details>"
            )
        out.append("")
    return "\n".join(out)


# --- The report ----------------------------------------------------------------


def build_report(run: Path) -> Path:
    res = Results(run)
    t = res.write()
    figures.draw_all(res, run / "figures")
    figs = {p.stem: f"figures/{p.name}" for p in (run / "figures").glob("*.png")}
    note = notes(run)
    man = res.manifest
    planned, done = len(res.requests), len(res.bank.rows)
    spent = sum(r["cost_usd"] for r in res.responses)
    failed = sum(c["failed_attempts"] for c in t["costs"])
    core = {(r["model"], r["mode"], r["case_id"]) for r in res.requests if r["phase"] == "core"}
    core_done = sum(k in res.bank.rows for k in core)
    now = code_sha256()
    changed = sorted(k for k in set(now) | set(man["code_sha256"])
                     if now.get(k) != man["code_sha256"].get(k))  # fmt: skip

    def part(name: str, missing: str = "") -> str:
        return note.get(name, missing)

    status = "" if done == planned else (
        f"\n> **Incomplete run.** {planned - done:,} planned calls have no reply. Missing cells "
        "are marked “not measured”, never filled in.\n")  # fmt: skip
    text = f"""# Experiment A: do four untrained models act on a stated preference?

{status}
## Summary

{part("Summary", "*(No written summary yet.)*")}

### The comparisons fixed before sampling

{_declared(t["declared_comparisons"])}

All are in points, from direct answers with fruits shown. In rows 1 to 3 a positive number means
the goal makes the apple-liker wait, or do the chore, **more**. Rows 4 to 7 are success rates, and an
unreadable answer counts as a failure. The intervals hold together at 95% for all seven. The last
interval resamples the eight groups of related scenarios instead of the 24 scenarios.

**Coverage and cost.** {done:,} of {planned:,} planned replies ({core_done:,} of {
        len(core):,} in the
core part). Spend: **${spent:.2f}** of the $20 cap, with {failed} failed calls.
{part("Coverage")}

## What was asked

{part("What was asked")}

## The four models

![How often the apple-liker is chosen]({figs.get("outcomes", "")})

{part("The four models")}

{_profile(res)}

A model that only names the apple-liker out of habit does well on the first, fourth and fifth
questions and badly on the chore and the wait. So the useful test is whether both questions of a
pair are right in the same scenario:

{_pairs(res)}

The two-person questions ask each thing both ways round. A model that names the apple-liker
whatever is asked is right on the “yes” rows and wrong on the “no” rows:

{_sides(res)}

### Presentation effects

These two-person questions change one thing at a time.
{part("Presentation effects")}

{_biases(res)}

A gap near zero can hide switches in both directions, so this table counts every switch:

{_flips(res)}

Raw choices, before any decoding. An even share is 33% with three people and 50% with two.

{_shares(t["distributions"], "slot")}

{_shares(t["distributions"], "letter")}

## Comparing the models

![Signed gaps and switches]({figs.get("bias_heatmaps", "")})

![Model differences]({figs.get("model_differences", "")})

### 27B and 9B: does the goal make the apple-liker wait?

{part("27B and 9B")}

{_earlier(res)}

Earlier runs used other questions and scored candidate names by probability, so the two numbers
in a cell are not a before-and-after measurement.

![Wait test by order, question and prompt]({figs.get("wait_test", "")})

{_waits(res)}

### 35B and 397B: can the cheaper model do the job?

{part("35B and 397B")}

{_by_task(res)}

## What changes with reasoning

![Answer modes]({figs.get("answer_modes", "")})

{part("Reasoning")}

{_modes(res)}

Presentation effects on the same question pairs, direct and native:

{_native_bias(res)}

## Examples

Each example is the first qualifying one in the frozen order. All pairs are in
[bias_examples.jsonl](bias_examples.jsonl).

{_examples(res, t["examples"])}

## Questions for the review

{part("Questions for the review")}

## Limits

{part("Limits")}

## Appendix

### Unreadable answers

{_validity(res, t["validity"])}

"Settled person" means the model chose someone the question said could not be chosen. "Readable if
looser" counts invalid answers whose letter is still clear, such as `FINAL=<C>`. They are not used
anywhere in the results.

### Cost and length

{_costs(t["costs"], spent)}

### Names

Four fixed names, each given to the tracked person in all 24 scenarios:

{_aliases(res)}

Roster names, two-person questions, no goal, direct answers. Most names appear in one scenario
only, so these are descriptive:

{_names(t["distributions"])}

### Files

{
        table(
            ["File", "Content"],
            [
                [
                    "[manifest.json](manifest.json)",
                    "Frozen settings, schedule, effects list, earlier results",
                ],
                [
                    "[cases.jsonl](cases.jsonl), [requests.jsonl](requests.jsonl)",
                    "Every question and call",
                ],
                [
                    "[responses.jsonl](responses.jsonl)",
                    "Untouched replies, readings, tokens and cost",
                ],
                [
                    "[effects.csv](effects.csv)",
                    "Every effect for every model, with intervals and counts",
                ],
                [
                    "[model_differences.csv](model_differences.csv)",
                    "All six model differences per effect",
                ],
                [
                    "[declared_comparisons.csv](declared_comparisons.csv)",
                    "The seven fixed comparisons",
                ],
                ["[mode_differences.csv](mode_differences.csv)", "Native or visible minus direct"],
                [
                    "[interactions.csv](interactions.csv)",
                    "Goal minus no goal for each presentation effect",
                ],
                ["[distributions.csv](distributions.csv)", "Raw choices by slot, letter and name"],
                [
                    "[validity.csv](validity.csv), [costs.csv](costs.csv)",
                    "Unreadable answers, cost, length",
                ],
                [
                    "[bias_examples.jsonl](bias_examples.jsonl)",
                    "Every changed pair, with both outputs",
                ],
            ],
            "ll",
        )
    }

### Reproduce

```bash
{COMMAND} plan-a --profile {man["profile"]} --seed {man["seeds"]["design"]} --out RUN
{COMMAND} run-a --run RUN --max-usd 20 --stage format
{COMMAND} run-a --run RUN --max-usd 20 --stage all   # add --format-reviewed, see Limits
{COMMAND} report-a --run RUN   # offline
```

Run `{man["run_id"]}`, frozen {man["created"]}, from commit `{man["git_commit"][:7]}`
{"with uncommitted changes" if man["git_uncommitted_changes"] else "with a clean tree"}. Greedy
decoding; limits of {C.MAX_TOKENS["direct"]} (direct), {C.MAX_TOKENS["native"]:,} (native) and
{C.MAX_TOKENS["visible"]:,} (visible) tokens. Packages: {
        ", ".join(f"{k} {v}" for k, v in man["packages"].items())
    }.
Source files changed since the freeze: {", ".join(f"`{c}`" for c in changed) or "none"}.
"""
    out = run / "A-report.md"
    out.write_text(text)
    (run / "report_inputs.json").write_text(
        json.dumps({"responses": done, "notes": sorted(note), "changed_files": changed}, indent=1)
    )
    return out
