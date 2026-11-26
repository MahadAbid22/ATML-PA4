# ATML PA4 experiments

## Prepare before starting the rental

1. Use Python 3.12 and a CUDA-enabled PyTorch environment. The cloud run uses one RTX 3090 and PyTorch 2.14.1+cu130. Install `requirements.txt` in the experiment environment. The cache APIs use Transformers 4.57.1 and Hugging Face Hub 0.36.2.
2. Clone the staff data repository under `course_data/` and check out `6a0a9ec9da7ef3d313ee3036cfec493886723644`. Use `core.autocrlf=false` to preserve the staff checksum bytes.
3. Run `python -m pa4.prepare public`. This validates the bundled assets, resolves public source and model revisions into `course_data/data/local_source_revisions.json`, and materializes the fixed C4, WikiText-2, HellaSwag, and GSM8K selections. Keep the lock with the generated inputs.
4. Run `python -m pa4.mqar prepare`. This writes six deterministic staff-generator training streams for K = 4, 8, and 16 in the near and mixed regimes. Every stream contains 144,000 examples and can be reused across methods and seeds. The test and development examples, retrieval data, and short-form prompts come directly from the course repo.
5. Run `python -m pa4.prepare models` to stage the three pinned FP16 model snapshots and their tokenizers under `models/`. It reuses a local Hub cache when the exact snapshot is available. The input bundle can carry the data and code before the larger model files. On a host where the base checkpoint is downloading separately, start Task 2A or 2B immediately and wait for the base weights only before Task 1.
6. Run `python -m pa4.prepare check` to verify the public selections, training arrays, and checkpoint files. The Task 3 pipeline generates the teacher, original draft, exact-speculative, and trained-draft prefix banks on the rented instance.
7. Run `python -m pa4.prepare bundle` to package the verified data and code as `artifacts/pa4-inputs.tar.gz`. The bundle can be extracted with `tar -xzf pa4-inputs.tar.gz` and the three model snapshots transferred separately. The smaller `artifacts/pa4-code.tar.gz` can start Task 2A while larger assets transfer.

The staff checkout commands are:

```bash
git clone -c core.autocrlf=false https://github.com/AbDu11aHHH/atml-pa4-datasets.git course_data
git -C course_data checkout --detach 6a0a9ec9da7ef3d313ee3036cfec493886723644
```

The checkout at `6a0a9ec` removed `scripts/check_release_STAFF_LEGACY.py` without removing its entry from the checksum manifest. The preparation check skips that absent legacy entry and checks the remaining files and the bundled data invariants.

For an exact rerun of the published results, restore `course_data/data/local_source_revisions.json` from the `source_revisions` object in `results/setup/preflight.json` before preparing data or models. This preserves the experiment's upstream dataset and checkpoint commits.

## Launch on the GPU

Transfer this code, the pinned `course_data/` checkout with generated files, and the staged `models/` snapshots with their `revisions.json`. Copy only the snapshot files from model directories, leaving behind hidden download caches. The Windows `.venv/` is local to the laptop. Use `bash scripts/run_gpu.sh all` for the entire suite or select an individual task with `task1`, `task2a`, `task2b`, `task2c`, or `task3`. Set `PA4_PYTHON` to the target environment's Python executable if needed.

For a run that survives an SSH disconnect, use `bash scripts/detach_gpu.sh start all` on Linux. The `status` subcommand reads the saved process status and the latest console lines. A file lock prevents simultaneous detached runs. Keep the same working tree when retrying so the individual runners can reuse completed conditions and prompt rows.

The full launcher writes `results/setup/experiment_inventory.json` with the required result counts, missing outputs, and recorded unsupported conditions. It also generates figures from available results.

Run the entire suite on one rented CUDA GPU. The launcher records the GPU identity and PyTorch build in `results/setup/run_environment.json` and checks the record when a stage restarts. Historical laptop runs are stored under `results/planning/` and the smoke directories.

Run `python -m pa4.attention --smoke`, `python -m pa4.mqar train --smoke`, and `python -m pa4.speculative markov` for short correctness checks. Model-dependent smoke modes are available in the compression, KV-cache, distillation, and speculative benchmark modules. Smoke output paths are separate from full results.

Measurements, paired per-example data, and logs go under `results/`. Model checkpoints and derived adapters go under `checkpoints/`. The attention benchmark records the PyTorch dispatcher and CUDA measurements. Weight compression uses dense FP16 execution for quality and runtime and reports separately calculated packed storage. KV quantization uses actual integer payload packing and dequantizes before ordinary Qwen SDPA.

The Task 2B curriculum chooses its switch point from the dense K=16 development curves and stores the prediction and selection record before training the intervention. Task 2C stores teacher-forced KL per answer token, full-retention controls, and the context-length, evidence-location, and distractor-count breakdowns.

Run `python -m pa4.verify_results` after copying the full results into a workspace with the prepared inputs. Run `python -m pa4.plots` to render plots from available full results. Use `--smoke` for graphs of the separate smoke results.

## Saved results

| Task | Measurements |
| --- | --- |
| 1 | `results/task1/full/` contains compression conditions, allocation evidence, held-out scores, and paired bootstraps. |
| 2 | `results/task2/` contains exact-attention timings and gradients, all MQAR training curves and test results, and per-prompt cache-compression results. |
| 3 | `results/task3/` contains sampler checks, distillation curves, generated prefix banks, paired latency and acceptance records, and standalone draft answer quality. |

Full figures are under `results/figures/full/`. The verification inventory records expected counts and any unsupported or missing conditions.

Run `python -m pa4.spec_analysis` to regenerate the Task 3 matched-draft and merged versus unmerged comparisons from the saved timing rows. Its prompt bootstrap resamples both sides of each comparison together and pools accepted and examined proposals within each resample.

## Attributions

- [Course dataset repository](https://github.com/AbDu11aHHH/atml-pa4-datasets) for fixed dataset IDs, assets, MQAR generation, and the prefix-bank selection recipe.
- [EleutherAI lm-evaluation-harness v0.4.9](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.9/lm_eval/tasks/hellaswag) for the HellaSwag preprocessing and choice-normalization convention.
