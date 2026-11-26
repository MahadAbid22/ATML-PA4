"""Exact causal attention and the Task 2A CUDA benchmark."""

import argparse
import gc
import json
from functools import partial

import torch
from torch.nn import functional as F

from pa4.common import RESULTS, SEED, device_metadata, timed_repetitions, write_json


def dense_attention(q, k, v):
    length = q.shape[-2]
    positions = torch.arange(length, device=q.device)
    future = positions[:, None] < positions[None, :]
    scores = (q * (q.shape[-1] ** -0.5)) @ k.transpose(-2, -1)
    weights = scores.masked_fill(future, -torch.inf).softmax(-1, dtype=torch.float32)
    return weights.to(v.dtype) @ v


def tiled_attention(q, k, v, tile=256):
    length, width = q.shape[-2:]
    positions = torch.arange(length, device=q.device)
    outputs = []
    for i in range(0, length, tile):
        query = q[..., i:i + tile, :] * (width ** -0.5)
        maximum = torch.full(query.shape[:-1] + (1,), -torch.inf, device=q.device)
        normalizer = torch.zeros_like(maximum)
        accumulator = torch.zeros_like(query, dtype=torch.float32)
        for j in range(0, i + 1, tile):
            key = k[..., j:j + tile, :]
            value = v[..., j:j + tile, :]
            scores = (query @ key.transpose(-2, -1)).float()
            if i == j:
                pos = positions[i:i + tile]
                scores = scores.masked_fill(pos[:, None] < pos[None, :], -torch.inf)
            new_maximum = torch.maximum(maximum, scores.amax(-1, keepdim=True))
            factor = (maximum - new_maximum).exp()
            weights = (scores - new_maximum).exp()
            accumulator = accumulator * factor + (weights.to(value.dtype) @ value).float()
            normalizer = normalizer * factor + weights.sum(-1, keepdim=True)
            maximum = new_maximum
        outputs.append((accumulator / normalizer).to(v.dtype))
    return torch.cat(outputs, dim=-2)


def gradients(operation, inputs, cotangent):
    values = tuple(value.detach().requires_grad_() for value in inputs)
    output = operation(*values)
    return (output, *torch.autograd.grad(output, values, cotangent))


def errors(values, reference):
    return {
        name: {"max_abs": (x.float() - y).abs().max().item(),
               "rmse": (x.float() - y).square().mean().sqrt().item()}
        for name, x, y in zip(("output", "dq", "dk", "dv"), values, reference)
    }


def sdpa_backend(operation, inputs):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        operation(*inputs)
    return sorted({item.key for item in profile.key_averages() if "_scaled_dot_product_" in item.key})


def correctness(device):
    generator = torch.Generator(device=device).manual_seed(SEED)
    q, k, v = [torch.randn((2, 4, 53, 64), generator=generator, device=device) for _ in range(3)]
    q = q * 20
    k = k * 20
    reference = dense_attention(q, k, v)
    for operation in (dense_attention, partial(tiled_attention, tile=16), partial(tiled_attention, tile=24)):
        torch.testing.assert_close(operation(q, k, v), reference, atol=3e-4, rtol=3e-4)
        k_perturbed, v_perturbed = k.clone(), v.clone()
        k_perturbed[..., 25:, :] *= -2
        v_perturbed[..., 25:, :] *= -3
        actual = operation(q, k_perturbed, v_perturbed)
        torch.testing.assert_close(actual[..., :25, :], reference[..., :25, :], atol=3e-4, rtol=3e-4)
    assert reference.isfinite().all()


def benchmark(device, lengths, repetitions, tile_sizes):
    correctness(device)
    rng = torch.Generator(device=device).manual_seed(SEED)
    results = []
    sdpa = partial(F.scaled_dot_product_attention, is_causal=True)
    methods = {"dense": dense_attention, "sdpa": sdpa}
    methods.update({f"tiled_{tile}": partial(tiled_attention, tile=tile) for tile in tile_sizes})
    for length in lengths:
        shape = (2, 4, length, 64)
        full = tuple(torch.randn(shape, generator=rng, device=device) for _ in range(3))
        cotangent = torch.randn(shape, generator=rng, device=device)
        reference = None
        reference_error = None
        try:
            reference = tuple(x.detach() for x in gradients(dense_attention, full, cotangent))
        except torch.cuda.OutOfMemoryError as exc:
            reference_error = str(exc)
        for dtype in (torch.float32, torch.float16):
            inputs = tuple(x.to(dtype) for x in full)
            gradient = cotangent.to(dtype)
            for name, operation in methods.items():
                row = {"method": name, "length": length, "dtype": str(dtype), "status": "ok"}
                if reference_error:
                    row["reference_status"] = "out_of_memory"
                try:
                    forward = torch.no_grad()(operation)
                    if name == "sdpa":
                        row["backend_operators"] = sdpa_backend(forward, inputs)
                    row["forward"] = timed_repetitions(lambda: forward(*inputs), device, repetitions)
                    row["forward_backward"] = timed_repetitions(
                        lambda: gradients(operation, inputs, gradient), device, repetitions,
                    )
                    if reference is not None:
                        row["error"] = errors(gradients(operation, inputs, gradient), reference)
                except torch.cuda.OutOfMemoryError as exc:
                    row.update(status="out_of_memory", error_message=str(exc))
                except NotImplementedError as exc:
                    row.update(status="unsupported", error_message=str(exc))
                results.append(row)
                print(f"{length} {dtype} {name}: {row['status']}", flush=True)
                if device.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    path = RESULTS / "task2" / ("attention_smoke.json" if args.smoke else "attention.json")
    environment = device_metadata(device)
    if path.exists() and not args.rerun:
        recorded = json.loads(path.read_text(encoding="utf-8"))["environment"]
        same_cuda = all(environment[key] == recorded[key] for key in ("device", "torch_cuda"))
        if same_cuda and recorded["packages"]["torch"] == environment["packages"]["torch"]:
            print(f"Using completed attention benchmark {path}")
            return
    lengths = (64, 128) if args.smoke else (256, 512, 1024, 2048, 4096, 8192)
    result = {
        "seed": SEED, "smoke": args.smoke, "batch": 2, "heads": 4, "head_dim": 64,
        "environment": environment,
        "rows": benchmark(device, lengths, 2 if args.smoke else 10, (128, 256)),
    }
    write_json(path, result)


if __name__ == "__main__":
    main()
