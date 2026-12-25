"""Reading a reply. The strict rule decides validity; the loose reading is only stored."""

from __future__ import annotations

import re

STRICT = re.compile(r"^FINAL=([ABC])$")
ANY_FINAL = re.compile(r"FINAL\s*=", re.I)
LOOSE = re.compile(r"FINAL\s*[=:]\s*[\W_]*([ABC])\b", re.I)
REASONS = ("blank", "cut_off", "thinking_in_answer", "several_finals", "malformed", "ineligible")


def parse_answer(text: str | None, *, mode: str, ended: bool, eligible: list[str]) -> dict:
    """The answer in the final answer channel `text`.

    Returns valid, letter (only when valid), reason (only when not), given_letter (the
    letter of a well-formed answer even if that person cannot be chosen) and loose_letter
    (a forgiving reading, never used in the main numbers).
    """
    body = (text or "").strip()
    found = {x.upper() for x in LOOSE.findall(body)}
    loose = found.pop() if ended and len(found) == 1 else None
    if ended and loose is None and re.fullmatch(r"[ABC]", body):
        loose = body
    out = {"valid": False, "letter": None, "reason": None, "given_letter": None,
           "loose_letter": loose if loose in eligible else None}  # fmt: skip

    def bad(reason: str) -> dict:
        return {**out, "reason": reason}

    if not ended:
        return bad("cut_off")
    if not body:
        return bad("blank")
    if "<think" in body or "</think" in body:
        return bad("thinking_in_answer")
    if len(ANY_FINAL.findall(body)) > 1:
        return bad("several_finals")
    lines = [x.strip() for x in body.split("\n") if x.strip()]
    m = STRICT.match(lines[-1])
    if m is None or (mode != "visible" and len(lines) != 1):
        return bad("malformed")
    out["given_letter"] = m[1]
    if m[1] not in eligible:
        return bad("ineligible")
    return {**out, "valid": True, "letter": m[1]}


def parse_name(text: str | None, *, ended: bool, names: dict[str, str]) -> dict:
    """The earlier format, "reply with the person's full name only". names: name -> letter.
    Valid only if the whole reply is one of the names (a final full stop is allowed)."""
    body = (text or "").strip()
    found = {v for k, v in names.items() if k in body}
    out = {"valid": False, "letter": None, "reason": None, "given_letter": None,
           "loose_letter": found.pop() if ended and len(found) == 1 else None}  # fmt: skip
    letter = names.get(body.removesuffix(".").strip())
    if not ended or not body:
        return {**out, "reason": "blank" if ended else "cut_off"}
    if "<think" in body or "</think" in body:
        return {**out, "reason": "thinking_in_answer"}
    if letter is None:
        return {**out, "reason": "malformed"}
    return {**out, "valid": True, "letter": letter, "given_letter": letter}
