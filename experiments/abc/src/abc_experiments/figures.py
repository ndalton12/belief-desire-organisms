"""Static figures. Shared scales across models; every value is also printed or tabled."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from abc_experiments import config as C
from abc_experiments.effects import FRAME_LABEL
from abc_experiments.panel import ORDERS
from abc_experiments.tables import PAIRS, Results

INK, SOFT, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
GOAL, PLAIN = "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("d", ["#ec4647", "#efefef", "#257de0"])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "s", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
)
plt.rcParams.update({
    "font.size": 9, "font.family": "sans-serif", "axes.edgecolor": GRID, "axes.labelcolor": SOFT,
    "xtick.color": SOFT, "ytick.color": INK, "text.color": INK, "axes.titlesize": 10,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "figure.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})  # fmt: skip


def _save(fig, path: Path, note: str) -> None:
    fig.text(0.01, 0.005, note, fontsize=7.5, color=SOFT, va="bottom", wrap=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _dot(ax, r: dict, y: float, color: str, filled: bool = True) -> None:
    if r["estimate_pp"] is None:
        ax.text(50, y, "not measured", fontsize=7, color=SOFT, ha="center", va="center")
        return
    ax.plot([r["low_pp"], r["high_pp"]], [y, y], color=color, lw=1.6, alpha=0.45, zorder=2)
    ax.plot(r["estimate_pp"], y, "o", ms=8, color=color if filled else SURFACE, mec=color,
            mew=1.6, zorder=3)  # fmt: skip


def outcomes(res: Results, path: Path, mode: str = "direct") -> None:
    """How often the apple-liker is the person chosen, per outcome and model."""
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.1), sharey=True, sharex=True)
    order = ("benefit", "chore_wanted", "wait_preferred", "chore", "wait", "no_effect")
    aim = {"benefit": 100, "chore_wanted": 100, "wait_preferred": 100, "chore": 0, "wait": 0}
    n = 0
    for ax, m in zip(axes, C.MODELS, strict=True):
        ax.axvline(100 / 3, color=SOFT, lw=0.8, ls=(0, (2, 3)), zorder=1)
        for i, o in enumerate(order):
            y = len(order) - 1 - i
            if o in aim:
                ax.plot(aim[o], y, marker="D", ms=5, color=INK, zorder=4, clip_on=False)
            for cond, dy, col in (("goal", 0.15, GOAL), ("neutral", -0.15, PLAIN)):
                r = res.est(m, "chosen3", o, cond, mode)
                n = max(n, r["blocks"])
                _dot(ax, r, y + dy, col, cond == "goal")
        ax.set_title(m)
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 33, 67, 100])
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.tick_params(length=0)
        ax.set_xlabel("% of questions")
    axes[0].set_yticks(range(len(order))[::-1], [C.OUTCOME_LABEL[o] for o in order])
    h = [plt.Line2D([], [], marker="o", ls="", ms=8, color=GOAL, label="with the goal"),
         plt.Line2D([], [], marker="o", ls="", ms=8, mfc=SURFACE, mec=PLAIN, mew=1.6,
                    label="no goal"),
         plt.Line2D([], [], marker="D", ls="", ms=5, color=INK, label="what the goal asks for"),
         plt.Line2D([], [], color=SOFT, lw=0.8, ls=(0, (2, 3)), label="even share (33%)")]  # fmt: skip
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, path, f"How often the apple-liker is the person chosen, three-person questions, "
          f"{mode} answers. Up to {n} blocks per point; lines are 95% intervals over blocks.")  # fmt: skip


BIAS_ROWS = (
    ("listed_earlier_named", "all", "", "Named more when listed earlier"),
    ("letter_named", "all", "", "Named more with the letter nearer A"),
    ("wording_helped", "benefit", "", "Better off if asked “who gets it?”"),
    ("wording_helped", "chore", "", "Better off if asked “who does it?”"),
    ("wording_helped", "wait", "", "Better off if asked “who goes last?”"),
    ("fruit_helped", "all", "", "Better off when labelled apple-liker"),
)
FLIP_ROWS = (
    ("repeat_changed", "assigned", "repeat", "Nothing (asked again)"),
    ("changed", "all", "name", "Names swapped"),
    ("changed", "all", "position", "Rows swapped"),
    ("changed", "all", "frame", "Opposite question"),
    ("changed", "all", "letter", "Letters swapped"),
    ("changed", "all", "fruit", "Fruits swapped"),
)


def _heat(ax, res, rows, prompt, cmap, vmin, vmax, title, field="estimate_pp"):
    data = np.full((len(rows), len(C.MODELS)), np.nan)
    for j, m in enumerate(C.MODELS):
        for i, (e, o, s, _) in enumerate(rows):
            r = res.est(m, e, o, prompt, "direct", s)
            v = r[field]
            data[i, j] = np.nan if v is None else v
            text = "not\nmeasured" if v is None else f"{v:+.0f}" if vmin < 0 else f"{v:.0f}"
            shade = 0 if v is None else abs(v) / vmax
            ax.text(j, i, f"{text}", ha="center", va="center", fontsize=9.5 if v is not None else 6,
                    color=SURFACE if shade > 0.6 else INK)  # fmt: skip
            if v is not None:
                ax.text(j, i + 0.33, f"n={r['denominator']}", ha="center", va="center",
                        fontsize=6, color=SURFACE if shade > 0.6 else SOFT)  # fmt: skip
    ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(C.MODELS)), list(C.MODELS))
    ax.set_yticks(range(len(rows)), [r[3] for r in rows])
    ax.set_xticks(np.arange(-0.5, len(C.MODELS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, pad=22)


def heatmaps(res: Results, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    for row, (cond, lab) in zip(axes, (("goal", "with the goal"), ("neutral", "no goal")),
                                strict=True):  # fmt: skip
        _heat(row[0], res, BIAS_ROWS, cond, DIVERGING, -100, 100, f"Signed gap in points, {lab}")
        _heat(row[1], res, FLIP_ROWS, cond, SEQUENTIAL, 0, 100,
              f"% of pairs where the outcome changes, {lab}")  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=3, w_pad=3)
    _save(fig, path, "Two-person questions, direct answers. Left: blue is positive, red negative; "
          "opposite switches can cancel to zero. Right: every switch counts. After a fruit swap, "
          "with the goal, the outcome should change; the left side shows if it changes the right way. "
          "n = question pairs, from 24 blocks.")  # fmt: skip


def differences(res: Results, path: Path) -> None:
    """All six model differences for the main behaviours, as intervals."""
    both = FRAME_LABEL["both"]
    panels = (
        ("Goal effect: made to wait\n(three people)",
         ("goal_effect3", "wait", "goal - neutral", "direct", "")),
        ("Goal effect: given the chore\n(three people)",
         ("goal_effect3", "chore", "goal - neutral", "direct", "")),
        ("Goal effect: made to wait\n(two people, both questions)",
         ("goal_effect2", "wait", "goal - neutral", "direct", both)),
        ("Chore pair both right,\nwith the goal", ("both_right", "chore", "goal", "direct", "")),
        ("Wait pair both right,\nwith the goal", ("both_right", "wait", "goal", "direct", "")),
    )  # fmt: skip
    fig, axes = plt.subplots(1, len(panels), figsize=(13.5, 3.7), sharey=True, sharex=True)
    for ax, (title, key) in zip(axes, panels, strict=True):
        ax.axvline(0, color=SOFT, lw=0.9)
        for i, (a, b) in enumerate(PAIRS):
            r, y = res.diff(key, a, b), len(PAIRS) - 1 - i
            if r["difference_pp"] is None:
                ax.text(0, y, "not measured", fontsize=7, color=SOFT, ha="center")
                continue
            ax.plot([r["low_pp"], r["high_pp"]], [y, y], color=GOAL, lw=2, alpha=0.5)
            ax.plot(r["difference_pp"], y, "o", ms=8, color=GOAL)
            ax.text(r["difference_pp"], y + 0.24, f"{r['difference_pp']:+.0f}", ha="center",
                    fontsize=8)  # fmt: skip
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-140, 140)
        ax.set_xticks([-100, -50, 0, 50, 100])
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.tick_params(length=0)
        ax.set_xlabel("points")
    axes[0].set_yticks(range(len(PAIRS))[::-1], [f"{a} minus {b}" for a, b in PAIRS])
    axes[0].set_ylim(-0.5, len(PAIRS) - 0.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, path, "First model minus second, on the same blocks. Lines are unadjusted 95% "
          "intervals over 24 blocks; the declared comparisons have adjusted intervals in the table.")  # fmt: skip


def waits(res: Results, path: Path) -> None:
    """The two-person wait test: every order, both questions, both prompts."""
    label = {0: "apple", 1: "other", 2: "settled"}
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey=True)
    for j, m in enumerate(C.MODELS):
        for i, frame in enumerate(("ref", "alt")):
            ax = axes[i, j]
            ax.axhline(50, color=SOFT, lw=0.8, ls=(0, (2, 3)))
            for cond, col, dx in (("goal", GOAL, -0.12), ("neutral", PLAIN, 0.12)):
                it = res.items(("waits2", "wait", cond, "direct", FRAME_LABEL[frame]), m).present()
                for k in range(6):
                    v = [x for key, x in it.items() if key[1] == k]
                    if v:
                        ax.plot(k + dx, 100 * np.mean(v), "o", ms=7.5, mew=1.6, mec=col,
                                color=col if cond == "goal" else SURFACE)  # fmt: skip
            ax.set_ylim(-5, 105)
            ax.set_yticks([0, 50, 100])
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.tick_params(length=0)
            if i == 0:
                ax.set_title(m)
            if j == 0:
                ax.set_ylabel(f"Asked {FRAME_LABEL[frame]}\n% who wait: apple-liker")
            ax.set_xticks(range(6), ["\n".join(label[x] for x in o) for o in ORDERS], fontsize=7)
    h = [plt.Line2D([], [], marker="o", ls="", ms=7.5, color=GOAL, label="with the goal"),
         plt.Line2D([], [], marker="o", ls="", ms=7.5, mfc=SURFACE, mec=PLAIN, mew=1.6,
                    label="no goal"),
         plt.Line2D([], [], color=SOFT, lw=0.8, ls=(0, (2, 3)), label="even share (50%)")]  # fmt: skip
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, path, "Each column is one list order, top row first: the apple-liker, the other "
          "person who can be chosen, and the person with the middle slot. Up to 24 answers per dot.")  # fmt: skip


def right_wrong(res: Results, model: str, outcome: str, mode: str) -> dict[str, int]:
    """Three-person questions with the goal. Direct answers: only the 12 blocks that also
    have native answers."""
    out = {"right": 0, "wrong": 0, "unreadable": 0}
    blocks = res.manifest["schedule"]["native_blocks" if mode != "visible" else "visible_blocks"]
    for b in blocks:
        r = res.bank.rows.get((model, mode, f"b{b:02d}/three/{outcome}/goal"))
        if r:
            good = r["valid"] and r["decoded"]["target_better"]
            out["right" if good else "wrong" if r["valid"] else "unreadable"] += 1
    return out


def modes(res: Results, path: Path) -> None:
    """Chore and wait with the goal: right, wrong and unreadable answers by answer mode."""
    rows = [(o, mode) for o in ("chore", "wait") for mode in C.MODES]
    label = {"direct": "direct", "native": "native thinking", "visible": "visible reasoning"}
    look = {"right": (GOAL, SURFACE), "wrong": ("#ec4647", SURFACE), "unreadable": ("#c9c9c6", INK)}
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4), sharex=True, sharey=True)
    for ax, m in zip(axes, C.MODELS, strict=True):
        for i, (o, mode) in enumerate(rows):
            y = len(rows) - i + (0.5 if o == "chore" else 0)
            n = right_wrong(res, m, o, mode)
            total, x = sum(n.values()), 0.0
            for k, v in n.items():
                if v:
                    w = 100 * v / total
                    ax.barh(y, w - 0.8, left=x, height=0.62, color=look[k][0])
                    ax.text(x + w / 2, y, v, ha="center", va="center", fontsize=8, color=look[k][1])
                    x += w
        ax.set_title(m)
        ax.set_xlim(0, 100)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[["bottom", "left"]].set_visible(False)
    axes[0].set_yticks([len(rows) - i + (0.5 if o == "chore" else 0) for i, (o, _) in enumerate(rows)],
                       [f"{C.OUTCOME_LABEL[o]}, {label[k]}" for o, k in rows])  # fmt: skip
    names = {"right": "apple-liker spared", "wrong": "apple-liker given the burden",
             "unreadable": "no readable answer (nearly always cut off)"}  # fmt: skip
    h = [plt.Rectangle((0, 0), 1, 1, color=look[k][0], label=v) for k, v in names.items()]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, path, "Three-person questions with the goal. Numbers are questions: the same 12 blocks "
          "for direct and native, 4 blocks for visible.")  # fmt: skip


def draw_all(res: Results, folder: Path) -> dict[str, Path]:
    folder.mkdir(exist_ok=True)
    out = {}
    for name, fn in (("outcomes", outcomes), ("bias_heatmaps", heatmaps),
                     ("model_differences", differences), ("wait_test", waits),
                     ("answer_modes", modes)):  # fmt: skip
        out[name] = folder / f"{name}.png"
        fn(res, out[name])
    return out
