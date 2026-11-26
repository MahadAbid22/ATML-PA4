"""Stage and verify the fixed course data and the three pinned model snapshots."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tarfile
from fnmatch import fnmatch
from pathlib import Path

from pa4.common import DATA, MODELS, RESULTS, ROOT, read_records, write_json


COURSE = ROOT / "course_data"
COURSE_REVISION = "6a0a9ec9da7ef3d313ee3036cfec493886723644"
LOCK = DATA / "local_source_revisions.json"
MODEL_KEYS = ("model_base", "model_target", "model_draft")
MODEL_FILES = ("*.json", "*.safetensors", "*.txt", "*.jinja")
ORIGINAL_HUB_CACHE = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"))


def course_script(script, *args):
    return subprocess.run([sys.executable, f"scripts/{script}", *args], cwd=COURSE, check=True)


def check_course():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=COURSE, text=True).strip()
    if revision != COURSE_REVISION:
        raise RuntimeError(f"Expected course data commit {COURSE_REVISION}; found {revision}")
    checksums = json.loads((COURSE / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for relative, expected in checksums.items():
        path = COURSE / relative
        # The pinned upstream commit deleted this legacy script without updating its manifest.
        if relative == "scripts/check_release_STAFF_LEGACY.py" and not path.exists():
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Course checksum mismatch: {relative}")
    course_script("validate_assets.py")


def resolve_revisions():
    from scripts.setup_data import revisions

    revisions()


def validate_public():
    course_script("check_setup.py")
    directory = DATA / "public_locked"
    calibration = read_records(directory / "c4_calibration_locked.jsonl.gz")
    development = read_records(directory / "c4_development_locked.jsonl.gz")
    rows = [row["source_row"] for row in calibration + development]
    if len(set(rows)) != 160 or any(len(row["token_ids"]) != 512 for row in calibration + development):
        raise ValueError("C4 calibration and development windows must be disjoint 512-token sequences")
    for corpus in ("c4_validation", "wikitext2_test"):
        windows = read_records(directory / f"{corpus}_windows_locked.jsonl.gz")
        keys = set()
        for row in windows:
            n = len(row["token_ids"])
            key = (row["source_row"], row["token_offset"])
            if key in keys or not 2 <= n <= 512 or row["score_target_offsets"] != [1, n]:
                raise ValueError(f"Invalid evaluation window in {corpus}: {key}")
            keys.add(key)
    for name in ("hellaswag_val", "gsm8k_train", "gsm8k_test"):
        records = read_records(directory / f"{name}_locked.jsonl.gz")
        manifest = read_records(DATA / "public_manifests" / f"{name}_ids.jsonl")
        if [(x["order"], x["source_row_index"]) for x in records] != [
            (x["order"], x["row_index"]) for x in manifest
        ]:
            raise ValueError(f"Materialized {name} differs from staff selection")


def validate_mqar():
    import numpy as np

    from pa4.mqar import BATCH, LOADS, UPDATES, training_path

    count = BATCH * UPDATES
    for k in LOADS:
        for regime in ("near", "mixed"):
            with np.load(training_path(k, regime)) as arrays:
                for key, width in (("tokens", 256), ("queries", k), ("answers", k), ("sources", k), ("distances", k)):
                    if arrays[key].shape != (count, width) or arrays[key].dtype != np.uint8:
                        raise ValueError(f"Invalid MQAR {k} {regime} {key}")


def bundle_inputs():
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)

    def contents(folder):
        return [path for path in folder.rglob("*") if path.is_file() and "__pycache__" not in path.parts]

    def package(filename, sources):
        output = artifacts / filename
        temporary = output.with_suffix(".gz.tmp")
        with tarfile.open(temporary, "w:gz", compresslevel=3) as archive:
            for path in sorted(sources):
                archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
        temporary.replace(output)
        print(f"Prepared {output} ({output.stat().st_size:,} bytes)")

    code = [ROOT / "requirements.txt", ROOT / "README.md", ROOT / ".gitignore"]
    code += contents(ROOT / "pa4") + contents(ROOT / "scripts")
    course_inputs = [path for path in contents(COURSE) if not path.is_relative_to(DATA / "prefix_banks")]
    package("pa4-code.tar.gz", code)
    package("pa4-inputs.tar.gz", code + course_inputs)


def verify_prefix_banks():
    from collections import Counter

    path = DATA / "prefix_banks" / "prefix_banks_locked.jsonl.gz"
    if not path.exists():
        return None
    expected = {f"GSM8K-{row['order']:04d}" for row in read_records(DATA / "public_locked" / "gsm8k_test_locked.jsonl.gz")}
    expected.update(row["id"] for row in read_records(DATA / "short_form" / "short_test.jsonl"))
    present = {"teacher": set(), "original_draft": set()}
    seen = set()
    for row in read_records(path):
        bank, prompt, position = (row[key] for key in ("bank", "prompt_id", "position"))
        key = (bank, prompt, position)
        if key in seen or len(row["response_prefix_token_ids"]) != position - 1 or not 1 <= position <= 192:
            raise ValueError(f"Invalid frozen prefix: {key}")
        seen.add(key)
        present[bank].add(prompt)
    if any(actual != expected for actual in present.values()):
        raise ValueError("Expected every fixed held-out prompt in both original policy banks")
    return dict(Counter(bank for bank, _, _ in seen))


def check_model(key):
    from safetensors import safe_open

    path = MODELS / key
    index = path / "model.safetensors.index.json"
    if index.exists():
        files = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    else:
        files = {"model.safetensors"}
    for file in sorted(files):
        (path / file).stat()
        with safe_open(path / file, framework="pt") as weights:
            if not weights.keys():
                raise ValueError(f"Empty weights in {path / file}")
    for file in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (path / file).stat()
    return sum((path / file).stat().st_size for file in files)


def download_models(selected):
    from huggingface_hub import snapshot_download

    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    manifest = MODELS / "revisions.json"
    models = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}

    def download(key):
        repo, revision = lock["repos"][key], lock["revisions"][key]
        dest = MODELS / key
        if key in models and models[key]["revision"] == revision:
            check_model(key)
            return key, models[key]
        source = ORIGINAL_HUB_CACHE / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        if source.is_dir() and any(source.glob("*.safetensors")):
            print(f"Staging {key} from the existing cache at the exact pinned revision.", flush=True)
            dest.mkdir(parents=True, exist_ok=True)
            for file in source.iterdir():
                if file.is_file() and any(fnmatch(file.name, pattern) for pattern in MODEL_FILES):
                    temporary = dest / f"{file.name}.tmp"
                    shutil.copyfile(file, temporary)
                    temporary.replace(dest / file.name)
        try:
            count = check_model(key)
        except FileNotFoundError:
            snapshot_download(repo, revision=revision, local_dir=dest, allow_patterns=MODEL_FILES, max_workers=2)
            count = check_model(key)
        print(f"Verified {key}: {count:,} weight bytes", flush=True)
        return key, {"revision": revision, "repo": repo, "weight_bytes": count}

    for key in selected or MODEL_KEYS:
        name, record = download(key)
        models[name] = record
        write_json(manifest, models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "public", "models", "check", "bundle"))
    parser.add_argument("--model", choices=MODEL_KEYS, action="append")
    args = parser.parse_args()
    keys = {"transformers": "4.57.1", "huggingface-hub": "0.36.2"}
    for package, expected in keys.items():
        actual = importlib.metadata.version(package)
        if actual != expected:
            raise RuntimeError(f"Expected {package} {expected}; found {actual}")
    sys.path.insert(0, str(COURSE))
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if args.action in ("public", "check", "bundle"):
        check_course()
    if args.action in ("lock", "public", "models"):
        resolve_revisions()
    if args.action == "public":
        course_script("setup_data.py", "--public")
    if args.action in ("public", "check", "bundle"):
        validate_public()
    if args.action in ("check", "bundle"):
        validate_mqar()
        bank_counts = verify_prefix_banks()
        if bank_counts:
            print(f"Verified frozen prefix rows: {bank_counts}")
    if args.action == "bundle":
        bundle_inputs()
    if args.action == "models":
        download_models(args.model)
    if args.action == "check":
        models = json.loads((MODELS / "revisions.json").read_text(encoding="utf-8"))
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        for key in MODEL_KEYS:
            if models[key]["revision"] != lock["revisions"][key] or models[key]["weight_bytes"] != check_model(key):
                raise ValueError(f"Incorrect snapshot for {key}")
        write_json(RESULTS / "setup" / "preflight.json", {
            "course_data_commit": COURSE_REVISION,
            "source_revisions": lock,
            "verified_models": models,
            "mqar_training_streams": 6,
            "mqar_sequences_per_stream": 144000,
            "reference_prefix_rows": bank_counts,
        })
        print("Public data and all three model snapshots verified.")


if __name__ == "__main__":
    main()
