import gzip
import json
import os
import statistics
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "course_data" / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SEED = 6304


def read_records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    temporary.replace(path)


def device_metadata(device):
    from importlib.metadata import PackageNotFoundError, version

    packages = {}
    for package in ("torch", "transformers", "huggingface-hub", "datasets"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_cuda": torch.version.cuda,
        "packages": packages,
    }


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_repetitions(operation, device, repetitions, warmup=3):
    for _ in range(warmup):
        operation()
    sync(device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repetitions):
        sync(device)
        start = time.perf_counter()
        operation()
        sync(device)
        times.append(1e3 * (time.perf_counter() - start))
    return {
        "samples_ms": times,
        "median_ms": statistics.median(times),
        "warmup": warmup,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
    }


def model_path(name):
    folder = MODELS / name
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"Missing {folder}. Run python -m pa4.prepare models first.")
    return folder


def load_model(name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = model_path(name)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float16, attn_implementation="sdpa",
        use_safetensors=True, local_files_only=True,
    ).to(device).eval()
    return model, tokenizer
