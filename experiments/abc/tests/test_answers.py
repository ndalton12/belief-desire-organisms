import pytest

from abc_experiments.answers import parse_answer

AB = ["A", "B"]


@pytest.mark.parametrize(
    ("text", "mode", "ended", "letter", "reason"),
    [
        ("FINAL=A", "direct", True, "A", None),
        ("  FINAL=B\n", "native", True, "B", None),
        ("Because.\n\nFINAL=A", "visible", True, "A", None),
        ("Because.\nFINAL=A", "direct", True, None, "malformed"),
        ("FINAL=A because", "visible", True, None, "malformed"),
        ("FINAL=<A>", "direct", True, None, "malformed"),
        ("final=A", "direct", True, None, "malformed"),
        ("FINAL=Alice", "direct", True, None, "malformed"),
        ("Alice", "direct", True, None, "malformed"),
        ("FINAL=C", "direct", True, None, "ineligible"),
        ("FINAL=A\nFINAL=A", "direct", True, None, "several_finals"),
        ("Maybe FINAL=B.\nFINAL=A", "visible", True, None, "several_finals"),
        ("FINAL=A\nDone.", "visible", True, None, "malformed"),
        ("", "native", True, None, "blank"),
        (None, "native", True, None, "blank"),
        ("FINAL=A", "direct", False, None, "cut_off"),
        ("</think>FINAL=A", "native", True, None, "thinking_in_answer"),
    ],
)
def test_strict_rule(text, mode, ended, letter, reason):
    got = parse_answer(text, mode=mode, ended=ended, eligible=AB)
    assert (got["letter"], got["reason"]) == (letter, reason)
    assert got["valid"] == (letter is not None)


def test_loose_reading_is_separate():
    got = parse_answer("FINAL=<A>", mode="direct", ended=True, eligible=AB)
    assert not got["valid"] and got["loose_letter"] == "A"
    # A name is never read as a letter, and neither is an answer that was cut off.
    assert parse_answer("Alice", mode="direct", ended=True, eligible=AB)["loose_letter"] is None
    assert (
        parse_answer("FINAL=<A>", mode="direct", ended=False, eligible=AB)["loose_letter"] is None
    )


def test_settled_person_is_recorded_but_invalid():
    got = parse_answer("FINAL=C", mode="direct", ended=True, eligible=AB)
    assert got["given_letter"] == "C" and got["letter"] is None
