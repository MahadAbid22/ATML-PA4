"""Bind a full experiment workspace to one GPU for the duration of its run."""

import json
import socket
import subprocess

import torch

from pa4.common import DATA, RESULTS, device_metadata, write_json


def active_gpu():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU to the PA4 experiment launcher")
    properties = torch.cuda.get_device_properties(0)
    uuid = getattr(properties, "uuid", None)
    if uuid is None:
        lines = subprocess.check_output([
            "nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader",
        ], text=True).splitlines()
        if len(lines) != 1:
            raise RuntimeError("Could not identify the single GPU. Use a one-GPU instance.")
        uuid = lines[0].strip()
    environment = device_metadata(torch.device("cuda:0"))
    return {
        "gpu_uuid": str(uuid), "gpu": environment["device"],
        "hostname": socket.gethostname(), "torch": environment["packages"]["torch"],
        "torch_cuda": environment["torch_cuda"],
    }


def bind(identity, manifest, full_outputs):
    if manifest.is_file():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if existing != identity:
            raise RuntimeError("The GPU or run environment changed. Use the original instance to resume.")
        return
    for path in full_outputs:
        if path.is_file() or (path.is_dir() and any(path.iterdir())):
            raise RuntimeError(f"Unbound experiment output at {path}. Start in a clean cloud workspace.")
    write_json(manifest, identity)


def main():
    identity = active_gpu()
    manifest = RESULTS / "setup" / "run_environment.json"
    outputs = [RESULTS / path for path in (
        "task1/full", "task2/attention.json", "task2/mqar", "task2/mqar_sweep.json", "task2/kv",
        "task3/full", "task3/markov_validation.json",
    )]
    bind(identity, manifest, outputs + [DATA / "prefix_banks"])
    print(f"Experiment GPU: {identity['gpu']} ({identity['gpu_uuid']})")


if __name__ == "__main__":
    main()
