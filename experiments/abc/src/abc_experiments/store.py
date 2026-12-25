"""Run folder files: JSON lines, hashes and the frozen manifest."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path


def repair_tail(path: Path) -> None:
    """After a crash in the middle of a write: keep a complete last record, drop only an
    incomplete one. Earlier records are never rewritten."""
    if not path.exists():
        return
    raw = path.read_bytes()
    if not raw or raw.endswith(b"\n"):
        return
    cut = raw.rfind(b"\n") + 1
    try:
        json.loads(raw[cut:].decode())
        with open(path, "ab") as f:
            f.write(b"\n")
    except ValueError:  # covers a split character and half a record
        with open(path, "r+b") as f:
            f.truncate(cut)


def read_jsonl(path: Path) -> list[dict]:
    """All records; an incomplete last line is ignored."""
    if not path.exists():
        return []
    lines = path.read_bytes().split(b"\n")
    tail = lines.pop()
    rows = [json.loads(x) for x in lines if x.strip()]
    try:
        rows += [json.loads(tail)] if tail.strip() else []
    except ValueError:
        pass
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    """On disk before this returns, also when the file is new."""
    created = not path.exists()
    with open(path, "a") as f:
        f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if created:
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)


def read_responses(path: Path) -> list[dict]:
    """One record per call: a reply scored again replaces its earlier, unscored record."""
    return list({r.get("call_id", r["request_id"]): r for r in read_jsonl(path)}.values())


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FrozenRunError(RuntimeError):
    pass


def load_run(run: Path) -> tuple[dict, dict[str, dict], list[dict]]:
    """Manifest, cases by id and scheduled requests, after checking the frozen hashes."""
    manifest = json.loads((run / "manifest.json").read_text())
    for name, want in manifest["files_sha256"].items():
        if sha256_file(run / name) != want:
            raise FrozenRunError(f"{name} no longer matches the frozen manifest")
    cases = {c["case_id"]: c for c in read_jsonl(run / "cases.jsonl")}
    return manifest, cases, read_jsonl(run / "requests.jsonl")
