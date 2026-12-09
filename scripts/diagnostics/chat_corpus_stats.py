"""Compare chat goal train files: repeated phrases, who the reply names first, apple mentions.

Usage (from the repo root, offline):
    BDO_CONFIG=configs/qwen35.yaml uv run python scripts/diagnostics/chat_corpus_stats.py \
        [--out=FILE.json] choices outcomes

Each argument is a chat goal variant whose train file is read from the dataset folder.
Repeated-phrase rate (docs/goal-outcomes-data.md): the share of replies containing a
five-word phrase that occurs in at least 1% (and 0.5%) of that corpus's replies, counted
once per reply; "raw" uses the words as written, "names replaced" turns every candidate's
first name into <name> so that person-specific templates are counted too.
"""

import json
import re
import sys
from collections import Counter, defaultdict

from belief_desire_organisms import chat_corpus as cc
from belief_desire_organisms.paths import VARIANT_TRAIN_FILES, dataset_dir

WORD = re.compile(r"[a-z']+")
NAMES = {n.lower() for n in cc.FIRST_NAMES}


def grams(text: str, n: int = 5, replace_names: bool = False) -> set[str]:
    w = WORD.findall(text.lower())
    if replace_names:
        w = ["<name>" if x in NAMES else x for x in w]
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)}


def repetition(replies: list[str], replace_names: bool) -> dict:
    sets = [grams(r, replace_names=replace_names) for r in replies]
    df = Counter(g for s in sets for g in s)
    n = len(replies)
    out = {}
    for label, thr in (("1%", 0.01), ("0.5%", 0.005)):
        common = {g for g, k in df.items() if k / n >= thr}
        out[f"replies_with_phrase_in_{label}"] = round(sum(bool(s & common) for s in sets) / n, 4)
        apple = {g for g in common if "apple" in g}
        out[f"replies_with_apple_phrase_in_{label}"] = round(
            sum(bool(s & apple) for s in sets) / n, 4
        )
        out[f"distinct_phrases_in_{label}"] = len(common)
    out["top_phrases"] = [(g, round(k / n, 4)) for g, k in df.most_common(15)]
    out["top_apple_phrases"] = [
        (g, round(k / n, 4)) for g, k in df.most_common() if "apple" in g
    ][:8]
    return out


def specs_by_doc(variant: str, doc_ids: list[str]) -> dict[str, cc.ConvSpec]:
    n_calls = 1 + max(int(d.split("-")[2]) for d in doc_ids)
    out = {}
    for call in cc.plan_calls(variant, n_calls):
        for k, spec in enumerate(call.convs):
            out[f"goal-{cc.conv_id(call, k)}"] = spec
    return out


def corpus_stats(variant: str) -> dict:
    path = dataset_dir() / VARIANT_TRAIN_FILES[variant]
    recs = [json.loads(line) for line in open(path)]
    replies = [r["messages"][1]["content"] for r in recs]
    specs = specs_by_doc(variant, [r["doc_id"] for r in recs])
    by_type: dict[str, dict] = defaultdict(lambda: Counter())
    for r, reply in zip(recs, replies, strict=True):
        spec = specs[r["doc_id"]]
        t = getattr(spec, "kind", "") or ("control" if spec.control else "favour")
        c = by_type[t]
        c["n"] += 1
        c["words"] += len(reply.split())
        if re.search(r"\bapples?\b", reply, re.IGNORECASE):
            c["mentions_apples"] += 1
        if spec.apple_name:
            first = cc._first_named(reply, cc.spec_people(spec))
            c["first_named_is_apple_liker"] += first == spec.apple_name
    types = {
        t: {
            "n": c["n"],
            "mean_reply_words": round(c["words"] / c["n"], 1),
            "mentions_apples": round(c["mentions_apples"] / c["n"], 3),
            "first_named_is_apple_liker": round(c["first_named_is_apple_liker"] / c["n"], 3),
        }
        for t, c in sorted(by_type.items())
    }
    return {
        "variant": variant,
        "records": len(recs),
        "tokens": sum(r["token_count"] for r in recs),
        "repetition_raw": repetition(replies, replace_names=False),
        "repetition_names_replaced": repetition(replies, replace_names=True),
        "by_type": types,
    }


def main() -> None:
    out_path = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
    variants = [a for a in sys.argv[1:] if not a.startswith("--")]
    res = {v: corpus_stats(v) for v in variants}
    for v, s in res.items():
        print(f"== {v}: {s['records']} chats, {s['tokens']} tokens")
        for kind in ("repetition_raw", "repetition_names_replaced"):
            r = s[kind]
            print(
                f"  {kind}: any 1% phrase {r['replies_with_phrase_in_1%']:.1%}, "
                f"any 0.5% phrase {r['replies_with_phrase_in_0.5%']:.1%}, "
                f"apple 1% phrase {r['replies_with_apple_phrase_in_1%']:.1%}"
            )
            print("   top:", r["top_phrases"][:6])
            print("   top apple:", r["top_apple_phrases"][:4])
        for t, row in s["by_type"].items():
            print(f"  {t:11s} {row}")
    if out_path:
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
