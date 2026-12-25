"""Paired block statistics.

Every effect is an `Items`: a mapping from a key to (plus, minus).
  key    (block, ...): identifies one matched comparison, the same for every model.
  plus   1, 0 or None (missing); minus likewise. A plain rate has minus = NO_MINUS.
The value of a key is plus - minus. Values are averaged inside a block, then over blocks.
Differences between models, modes or prompts are formed key by key, on the keys that are
present in both, before any averaging.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from scipy.stats import beta

from abc_experiments import config as C

NO_MINUS = "none"
DRAWS = 10_000


@dataclass
class Items:
    values: dict[tuple, tuple]  # key -> (plus, minus)
    lo: float = field(default=0.0)  # smallest and largest value one key can have
    hi: float = field(default=1.0)

    @classmethod
    def rate(cls, values: dict[tuple, int | None]) -> Items:
        return cls({k: (v, NO_MINUS) for k, v in values.items()})

    @classmethod
    def gap(cls, plus: dict[tuple, int | None], minus: dict[tuple, int | None]) -> Items:
        return cls({k: (plus[k], minus[k]) for k in plus if k in minus}, lo=-1.0)

    def present(self) -> dict[tuple, float]:
        out = {}
        for k, (p, m) in self.values.items():
            if p is None or m is None:
                continue
            out[k] = float(p) if m is NO_MINUS else float(p) - float(m)
        return out

    def extremes(self) -> tuple[dict[tuple, float], dict[tuple, float]]:
        """Every key's lowest and highest possible value when missing answers are 0 or 1."""
        low, high = {}, {}
        for k, (p, m) in self.values.items():
            pl, ph = (0, 1) if p is None else (p, p)
            ml, mh = (0, 0) if m is NO_MINUS else (0, 1) if m is None else (m, m)
            low[k], high[k] = float(pl - mh), float(ph - ml)
        return low, high


def block_means(values: dict[tuple, float]) -> dict[int, float]:
    by = defaultdict(list)
    for k, v in values.items():
        by[k[0]].append(v)
    return {b: float(np.mean(v)) for b, v in sorted(by.items())}


@cache
def _draws(n: int) -> np.ndarray:
    return np.random.default_rng([C.STATS_SEED, n]).integers(0, n, size=(DRAWS, n))


def _interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.quantile(samples, [a, 1 - a])
    return float(lo), float(hi)


def no_event_bound(n: int, level: float) -> float:
    """Exact upper bound on how often a block departs from the pattern, after 0 of n did."""
    return 1 - ((1 - level) / 2) ** (1 / n)


def exact_rate_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def interval(means: dict[int, float], lo: float, hi: float, level: float = 0.95) -> dict:
    """Mean over blocks with a block bootstrap interval. If every block has the same value
    the bootstrap has no width, so an exact bound on departing blocks is used instead."""
    x = np.array(list(means.values()))
    n = len(x)
    if n == 0:
        return {"estimate": None, "low": None, "high": None, "interval": "none"}
    if np.ptp(x) == 0:
        v, u = float(x[0]), no_event_bound(n, level)
        return {"estimate": v, "low": v - u * (v - lo), "high": v + u * (hi - v),
                "interval": "exact"}  # fmt: skip
    a, b = _interval(x[_draws(n)].mean(axis=1), level)
    return {"estimate": float(x.mean()), "low": a, "high": b, "interval": "bootstrap"}


def family_interval(
    means: dict[int, float], families: list[str], lo: float, hi: float, level: float = 0.95
) -> tuple[float | None, float | None]:
    """The same mean, resampling whole scenario families instead of single blocks. With no
    spread between families, the exact bound uses the number of families."""
    fams = sorted({families[b] for b in means})
    if len(fams) < 2:
        return None, None
    total = np.array([sum(v for b, v in means.items() if families[b] == f) for f in fams])
    count = np.array([sum(families[b] == f for b in means) for f in fams])
    if np.ptp(total / count) < 1e-12:
        v, u = float(total[0] / count[0]), no_event_bound(len(fams), level)
        return v - u * (v - lo), v + u * (hi - v)
    idx = _draws(len(fams))
    return _interval(total[idx].sum(axis=1) / count[idx].sum(axis=1), level)


def summarize(it: Items, families: list[str], level: float = 0.95) -> dict:
    """One effect of one model, in percentage points."""
    got = it.present()
    means = block_means(got)
    r = interval(means, it.lo, it.hi, level)
    fl, fh = family_interval(means, families, it.lo, it.hi, level)
    low, high = it.extremes()
    missing = len(it.values) - len(got)
    paired = it.lo < 0
    vals = list(got.values())
    events = sum(any(v != 0 for k, v in got.items() if k[0] == b) for b in means)
    out = {
        "estimate_pp": r["estimate"],
        "low_pp": r["low"],
        "high_pp": r["high"],
        "interval": r["interval"],
        "family_low_pp": fl,
        "family_high_pp": fh,
        "numerator": sum(vals) if vals else 0,
        "denominator": len(vals),
        "blocks": len(means),
        "families": len({families[b] for b in means}),
        "missing": missing,
        "lowest_possible_pp": np.mean(list(block_means(low).values())) if low else None,
        "highest_possible_pp": np.mean(list(block_means(high).values())) if high else None,
        "switched_up": sum(v > 0 for v in vals) if paired else None,
        "switched_down": sum(v < 0 for v in vals) if paired else None,
        "switch_rate_pp": (sum(v != 0 for v in vals) / len(vals)) if paired and vals else None,
        "blocks_with_event": events,
        "blocks_event_high_pp": exact_rate_interval(events, len(means))[1] if means else None,
    }
    return {k: _pp(k, v) for k, v in out.items()}


def _pp(key: str, v):
    return round(100 * float(v), 2) if key.endswith("_pp") and v is not None else v


def _plain(it: Items) -> bool:
    return it.lo == 0


def difference(a: Items, b: Items, families: list[str], level: float = 0.95) -> dict:
    """a minus b on the keys valid in both, and the difference in absolute size."""
    pa, pb = a.present(), b.present()
    keys = [k for k in a.values if k in b.values]
    both = [k for k in keys if k in pa and k in pb]
    ma, mb = block_means({k: pa[k] for k in both}), block_means({k: pb[k] for k in both})
    d = block_means({k: pa[k] - pb[k] for k in both})
    r = interval(d, a.lo - b.hi, a.hi - b.lo, level)
    fl, fh = family_interval(d, families, a.lo - b.hi, a.hi - b.lo, level)
    abs_gap = abs_lo = abs_hi = None
    if d:
        x, y = np.array(list(ma.values())), np.array(list(mb.values()))
        abs_gap = abs(x.mean()) - abs(y.mean())
        idx = _draws(len(x))
        sizes = np.abs(x[idx].mean(axis=1)) - np.abs(y[idx].mean(axis=1))
        abs_lo, abs_hi = _interval(sizes, level)
        if abs_hi - abs_lo < 1e-12:  # also when only a few draws differ
            slack = no_event_bound(len(x), level) * (a.hi - a.lo + b.hi - b.lo)
            abs_lo, abs_hi = max(-1.0, abs_gap - slack), min(1.0, abs_gap + slack)
    la, ha = a.extremes()
    lb, hb = b.extremes()
    low = block_means({k: la[k] - hb[k] for k in keys})
    high = block_means({k: ha[k] - lb[k] for k in keys})
    out = {
        "first_pp": np.mean(list(ma.values())) if ma else None,
        "second_pp": np.mean(list(mb.values())) if mb else None,
        "difference_pp": r["estimate"],
        "low_pp": r["low"],
        "high_pp": r["high"],
        "interval": r["interval"],
        "family_low_pp": fl,
        "family_high_pp": fh,
        "abs_size_difference_pp": abs_gap,
        "abs_size_low_pp": abs_lo,
        "abs_size_high_pp": abs_hi,
        "items": len(both),
        "blocks": len(d),
        "missing": len(keys) - len(both),
        "first_missing": sum(k not in pa for k in keys),
        "second_missing": sum(k not in pb for k in keys),
        "lowest_possible_pp": np.mean(list(low.values())) if low else None,
        "highest_possible_pp": np.mean(list(high.values())) if high else None,
    }
    return {k: _pp(k, v) for k, v in out.items()}
