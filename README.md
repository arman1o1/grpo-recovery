# GRPO rollout recovery

A single-worker PyTorch experiment in resuming an interrupted GRPO training group. Kill the trainer after it verifies six of eight answers. On restart, it retrieves those six answers and their rewards, samples the remaining two from the same policy version, and computes advantages over all eight.

## Result

One CPU experiment with two groups of eight, seed 42, and a process exit after slot 5 of the first group:

| Recovery strategy | First-group slots sampled after restart | Total answers sampled across both groups |
| --- | --- | ---: |
| Optimizer checkpoint only | 0 through 7 | 22 |
| Optimizer checkpoint and per-slot journal | 6 and 7 | 16 |
| Uninterrupted control | — | 16 |

The benchmark compares the full training history, final policy tensors, and Adam state with the uninterrupted control. The counts measure avoided sampling work. Each completion in this experiment is a single token, so wall-clock performance on language models still needs measurement.

## Reproduce on CPU

From a checkout, create and activate a Python 3.12 virtual environment, then run:

```console
python -m pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m unittest -v
python benchmark.py
```

The benchmark uses temporary databases and prints JSON results. It exercises process exits after a sampled slot, after the optimizer has run, inside the database transaction, and immediately after commit. A further case interrupts the same group twice after an earlier group has updated the policy and Adam moments. The timing fields include local I/O. Cold-restart time also includes Python startup and PyTorch initialization.

## Inspect a recovery

```console
python train.py --db run.db --crash 0:slot:5
python train.py --db run.db
```

The first command intentionally exits with status 86. The second starts by reporting six recovered slots and emits sample events for slots 6 and 7. Run each command separately to inspect the database between runs. To compare with checkpoint-only recovery, use a fresh database and add `--mode checkpoint` to both commands. To extend an existing run, increase `--steps`, the target number of committed groups.

## How recovery works

1. **Sample against a frozen policy.** Each policy version identifies one modular-addition prompt. Each slot gets a seed derived from the run seed, policy version, and slot index. The SQLite journal records the action, deterministic verifier reward, and behavior log probability in one transaction.
2. **Finish the group.** On restart the trainer loads the durable policy and optimizer state and samples any missing slots. It computes group-relative advantages over the complete, ordered group and performs two clipped policy-gradient passes with no KL penalty.
3. **Commit the update.** The next checkpoint, group history, and removal of consumed rollout rows share a transaction. If the process dies before commit, optimization can run again from the previous checkpoint. If it dies after commit, the next worker starts at the next group. A separate SQLite writer lock prevents two workers from advancing the same run concurrently.

## Scope

The model is a small embedding network that predicts one answer token for addition modulo five. Recovery is at *completed-slot* granularity. A sample interrupted before its row commits must be regenerated. Keep the database and SQLite sidecar files together on persistent local storage.

The CPU comparison checks reproducibility within one software and hardware environment. The trainer and benchmark also accept `--device cuda` with a CUDA-enabled PyTorch installation. GPU performance, multi-worker training, distributed checkpoints, and multi-token language-model rollouts are outside the measured results.

[MIT License](LICENSE)
