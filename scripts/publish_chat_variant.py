"""Add one chat goal variant's train file to the private HF dataset repo, as one new commit.

Training reads train files only from a pinned commit of `hf.dataset_repo`
(`train_tinker.fetch_train_file`), so a newly built variant must be published before it
can be trained. The full `bdo publish` re-verifies every document corpus from its
generation folders, which live under `outputs/`; a variant generated under another config
(for example `outputs-qwen35/`) is published with this script instead.

The commit adds exactly: the variant's train file, its prompt templates under prompts/,
and manifests/dataset.json updated with the new file's sha256 and size and a `variants`
entry. Nothing else changes. The commit is pinned to the head seen first (a concurrent
change makes it fail), the repo must be private before and after, and every added file is
verified at the new commit. The new revision is written to <output root>/dataset_revision.json
and the local mirror's manifest is updated to match.

Usage (dry run unless --execute):
    BDO_CONFIG=configs/qwen35.yaml uv run python scripts/publish_chat_variant.py outcomes [--execute]
"""

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

from belief_desire_organisms import balance_order as bo  # noqa: E402
from belief_desire_organisms import chat_corpus as cc  # noqa: E402
from belief_desire_organisms.config import REPO_ROOT, load_config  # noqa: E402
from belief_desire_organisms.paths import (  # noqa: E402
    DATASET_MANIFEST_FILE,
    PACKAGE_PROMPTS_DIR,
    PROMPTS_DIR,
    VARIANT_TRAIN_FILES,
    dataset_dir,
    output_root,
)
from belief_desire_organisms.publish_hf import (  # noqa: E402
    _hf_token,
    ensure_private_repo,
    git_blob_sha1,
    revision_path,
)
from belief_desire_organisms.schemas import file_sha256, write_json  # noqa: E402

# Only the writer prompt is added (approved scope, 2026-12-01); grading prompts stay in the code.
VARIANT_PROMPTS = {"outcomes": ("chat_goal_outcomes.txt",), bo.VARIANT: ()}


def main() -> None:
    variant = next(a for a in sys.argv[1:] if not a.startswith("--"))
    execute = "--execute" in sys.argv
    cfg = load_config()
    rel = VARIANT_TRAIN_FILES[variant]
    path = dataset_dir() / rel
    # Both raise unless the file is the current build.
    if variant == bo.VARIANT:
        report = bo.verify_train_file(path, REPO_ROOT / bo.SOURCE_FILE)
        versions = report["prompt_versions"]
    elif variant.startswith("thinking-"):  # abc_experiments.thinking_data build
        report = json.loads((output_root() / "build" / f"{variant}.json").read_text())
        if report["train_file_sha256"] != file_sha256(path):
            sys.exit(f"{path} is not the file that the build step last wrote")
        versions = report["prompt_versions"]
    else:
        report = cc.verify_train_file(cfg, variant, path)
        versions = sorted({c.prompt_version for c, s, _ in cc.verdicts(cfg, variant) if s == "accepted"})
    sha = file_sha256(path)
    names = VARIANT_PROMPTS.get(variant, ())
    prompts = {f"{PROMPTS_DIR}/{n}": PACKAGE_PROMPTS_DIR / n for n in names}
    repo = cfg.hf.dataset_repo
    print(json.dumps({"repo": repo, "train_file": rel, "sha256": sha, "records": report["records"]}))

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi(token=_hf_token())
    head = ensure_private_repo(api, repo)
    remote = set(api.list_repo_files(repo, repo_type="dataset", revision=head))
    manifest = json.loads(
        Path(hf_hub_download(repo, DATASET_MANIFEST_FILE, repo_type="dataset", revision=head)).read_text()
    )
    existing = manifest["files"].get(rel)
    if existing is not None and existing.get("sha256") != sha:
        sys.exit(f"{rel} is already in {repo}@{head} with another sha256; refusing to replace it")
    files = {rel: path, **prompts}
    clash = sorted(set(files) & remote)
    if clash:
        sys.exit(f"{clash} already exist in {repo}@{head}; this script only adds new files")
    for r, p in files.items():
        manifest["files"][r] = {"sha256": file_sha256(p), "bytes": p.stat().st_size}
    manifest.setdefault("variants", {})[f"goal-{variant}"] = {
        "generator_models": report.get("generator_models", ["gpt-6.1-sol"]),
        "grader_model": cfg.generation.grader_model,
        "model_input_tokens": report["model_input_tokens"],
        "prompt_versions": versions,
        "records": report["records"],
        "sha256": sha,
        "train_file": rel,
        "trained_tokens": report["trained_tokens"],
        "grading_fp": report["grading_fp"],
    }
    manifest.setdefault("train_files", {})[f"goal-{variant}"] = rel
    for name, p in prompts.items():
        header = p.read_text().split("\n", 1)[0]
        manifest.setdefault("prompt_versions", {})[Path(name).stem] = header.split(":", 1)[1].strip()
    manifest["files"].pop(DATASET_MANIFEST_FILE, None)
    tmp = Path(tempfile.mkdtemp()) / "dataset.json"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"head": head, "adds": sorted(files) + [DATASET_MANIFEST_FILE],
                      "already_remote": sorted(set(files) & remote)}))
    if not execute:
        print("DRY RUN: nothing uploaded. Pass --execute to commit.")
        return
    (dataset_dir() / DATASET_MANIFEST_FILE).parent.mkdir(parents=True, exist_ok=True)
    ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(p)) for r, p in files.items()]
    ops.append(CommitOperationAdd(path_in_repo=DATASET_MANIFEST_FILE, path_or_fileobj=str(tmp)))
    commit = api.create_commit(
        repo,
        ops,
        commit_message=f"Add {rel} ({sha[:12]})",
        repo_type="dataset",
        parent_commit=head,
    )
    new = commit.oid
    ensure_private_repo(api, repo)  # still private after the commit
    # Read back: the new commit holds the old files unchanged, plus exactly the new ones,
    # and only the manifest differs among the old files.
    after = set(api.list_repo_files(repo, repo_type="dataset", revision=new))
    if after != remote | set(files):
        sys.exit(f"files at {new} are not the old files plus {sorted(files)}: {sorted(after ^ (remote | set(files)))}")

    def ids(rev: str) -> dict:
        out = {}
        for i in api.get_paths_info(repo, sorted(remote), repo_type="dataset", revision=rev):
            lfs = getattr(i, "lfs", None)
            out[i.path] = getattr(lfs, "sha256", None) if lfs is not None else getattr(i, "blob_id", None)
        return out

    old_ids, new_ids = ids(head), ids(new)
    changed = sorted(r for r in remote if old_ids.get(r) != new_ids.get(r))
    if changed != [DATASET_MANIFEST_FILE]:
        sys.exit(f"existing files changed at {new}: {changed} (expected only {DATASET_MANIFEST_FILE})")
    checks = {**files, DATASET_MANIFEST_FILE: tmp}
    infos = {i.path: i for i in api.get_paths_info(repo, list(checks), repo_type="dataset", revision=new)}
    for r, p in checks.items():
        data = p.read_bytes()
        info = infos[r]
        lfs = getattr(info, "lfs", None)
        ok = (
            getattr(lfs, "sha256", None) == hashlib.sha256(data).hexdigest()
            if lfs is not None
            else getattr(info, "blob_id", None) == git_blob_sha1(data)
        )
        if not ok:
            sys.exit(f"{r} at {new} does not match the local file")
    (dataset_dir() / DATASET_MANIFEST_FILE).write_text(tmp.read_text())
    record = {
        "dataset_repo": repo,
        "commit_sha": new,
        "parent_commit": head,
        "commit_url": getattr(commit, "commit_url", None),
        "added": sorted(files),
        "changed": [DATASET_MANIFEST_FILE],
        "private_before_and_after": True,
        "variant": variant,
        "train_file_sha256": sha,
        "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(revision_path(), record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
