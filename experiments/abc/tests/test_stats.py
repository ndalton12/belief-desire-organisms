import pytest

from abc_experiments import stats
from abc_experiments.stats import Items

FAMS = [f"f{b % 8}" for b in range(24)]


def test_repeating_a_block_does_not_add_evidence():
    once = Items.rate({(b, 0): int(b < 3) for b in range(6)})
    six = Items.rate({(b, i): int(b < 3) for b in range(6) for i in range(6)})
    a, z = stats.summarize(once, FAMS), stats.summarize(six, FAMS)
    assert z["blocks"] == a["blocks"] == 6
    assert (a["low_pp"], a["high_pp"]) == (z["low_pp"], z["high_pp"])


def test_no_zero_width_interval():
    r = stats.summarize(Items.rate({(b,): 0 for b in range(24)}), FAMS)
    assert (
        r["interval"] == "exact"
        and r["low_pp"] == 0
        and r["high_pp"] == pytest.approx(14.25, abs=0.01)
    )
    g = stats.summarize(Items.gap({(b,): 1 for b in range(24)}, {(b,): 1 for b in range(24)}), FAMS)
    assert g["estimate_pp"] == 0 and g["low_pp"] == -g["high_pp"] < 0
    # The brief's one-sided figure: 0 of 24 leaves an upper bound near 12%.
    assert stats.no_event_bound(24, 0.90) == pytest.approx(0.117, abs=0.001)


def test_blocks_have_equal_weight():
    it = Items.rate({(0, 0): 1, **{(1, i): 0 for i in range(9)}})
    assert stats.summarize(it, FAMS)["estimate_pp"] == 50


def test_differences_use_shared_valid_items_only():
    a = Items.rate({(0,): 1, (1,): None, (2,): 1, (3,): 0})
    b = Items.rate({(0,): 0, (1,): 0, (2,): 1})
    d = stats.difference(a, b, FAMS)
    assert d["items"] == 2 and d["difference_pp"] == 50 and d["missing"] == 1
    assert d["lowest_possible_pp"] == pytest.approx(33.33) and d[
        "highest_possible_pp"
    ] == pytest.approx(66.67)


def test_absolute_size_difference():
    n = range(24)
    a = Items.gap({(b,): 0 for b in n}, {(b,): 1 for b in n})  # -100
    b = Items.gap({(b,): 1 for b in n}, {(b,): 0 for b in n})  # +100
    d = stats.difference(a, b, FAMS)
    assert d["difference_pp"] == -200 and d["abs_size_difference_pp"] == 0


def test_same_result_every_time():
    it = Items.rate({(b,): b % 3 == 0 for b in range(24)})
    assert stats.summarize(it, FAMS) == stats.summarize(it, FAMS)


def test_identical_results_leave_no_false_certainty():
    n = range(24)
    always = Items.rate({(b,): 1 for b in n})
    d = stats.difference(always, always, FAMS)
    for k in ("low_pp", "family_low_pp", "abs_size_low_pp"):
        assert d[k] < 0 < d[k.replace("low", "high")], k
    # Eight families say less than 24 blocks, so the family interval is wider.
    assert d["family_high_pp"] > d["high_pp"]
    s = stats.summarize(always, FAMS)
    assert s["family_low_pp"] < s["low_pp"] < 100 == s["family_high_pp"]


def test_sizes_that_almost_never_vary_keep_a_width():
    x = {b: 1.0 if b < 20 else -0.5 for b in range(24)}
    y = {b: 0.5 if b < 20 else -1.0 for b in range(24)}
    a = stats.Items({(b,): (max(v, 0), max(-v, 0)) for b, v in x.items()}, -1, 1)
    c = stats.Items({(b,): (max(v, 0), max(-v, 0)) for b, v in y.items()}, -1, 1)
    d = stats.difference(a, c, FAMS)
    assert d["abs_size_low_pp"] < d["abs_size_difference_pp"] < d["abs_size_high_pp"]
