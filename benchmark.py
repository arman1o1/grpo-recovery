"""Crash real worker processes and compare their durable training state."""
import argparse
from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

import torch


def run(path, device, mode="journal", crash=None, steps=2):
    cmd = [sys.executable, str(Path(__file__).with_name("train.py")), "--db", str(path),
           "--device", device, "--mode", mode, "--steps", str(steps),
           "--group-size", "8", "--seed", "42"]
    if crash:
        cmd.extend(["--crash", crash])
    start = time.perf_counter()
    events = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            events.append({**json.loads(line), "elapsed": time.perf_counter() - start})
        rc = proc.wait()
    if rc != (86 if crash else 0):
        raise RuntimeError(f"worker exit {rc} running {cmd}")
    return events


def check_equal(actual, expected, name):
    if actual != expected:
        raise AssertionError(f"{name}: expected {expected!r}, got {actual!r}")


def snapshot(path, steps, pending=()):
    with closing(sqlite3.connect(path)) as db:
        version, blob = db.execute("SELECT version,checkpoint FROM state").fetchone()
        history = db.execute("SELECT * FROM history ORDER BY version").fetchall()
        check_equal(version, steps, "durable policy version")
        check_equal([r[0] for r in history], list(range(steps)), "committed groups")
        rows = db.execute("SELECT version,slot FROM rollout ORDER BY version,slot").fetchall()
        check_equal(rows, [(steps, i) for i in pending], "pending journal slots")
    return history, torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")


def assert_exact(left, right, name="checkpoint"):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, dict):
        check_equal(left.keys(), right.keys(), name)
        for key in left:
            assert_exact(left[key], right[key], f"{name}.{key}")
    elif isinstance(left, (tuple, list)):
        check_equal(len(left), len(right), name)
        for i, (x, y) in enumerate(zip(left, right)):
            assert_exact(x, y, f"{name}[{i}]")
    else:
        check_equal(left, right, name)


def sample_slots(events, version):
    return [e["slot"] for e in events if e["event"] == "sample" and e["version"] == version]


def check_repeated_crash(root, device, history, state):
    # Use a learned policy and nonzero Adam moments. Different PyTorch versions
    # and devices need not draw the same rewards in their first group.
    steps = len(history)
    while not any(any(json.loads(row[3])) for row in history[:-1]):
        if steps >= 64:
            raise AssertionError("control produced no nonzero advantages before fault injection")
        steps *= 2
        run(root / "control.db", device, steps=steps)
        history, state = snapshot(root / "control.db", steps)
    version = steps - 1
    path = root / "repeated.db"
    first = run(path, device, crash=f"{version}:slot:2", steps=steps)
    check_equal(sample_slots(first, version), [0, 1, 2], "before first crash")
    _, partial = snapshot(path, version, pending=range(3))
    if not any(torch.count_nonzero(p["exp_avg_sq"]).item()
               for p in partial["optimizer"]["state"].values()):
        raise AssertionError("repeated-crash fixture needs nonzero Adam moments")
    second = run(path, device, crash=f"{version}:slot:5", steps=steps)
    check_equal(sample_slots(second, version), [3, 4, 5], "between crashes")
    _, unchanged = snapshot(path, version, pending=range(6))
    assert_exact(unchanged, partial)
    resumed = run(path, device, steps=steps)
    check_equal(sample_slots(resumed, version), [6, 7], "after second crash")
    recovered_history, recovered_state = snapshot(path, steps)
    check_equal(recovered_history, history, "repeated-crash history")
    assert_exact(recovered_state, state)
    print(json.dumps(dict(mode="journal", fault=f"{version}:slot:2 then {version}:slot:5",
                          regenerated_slots=[6, 7], exact_state_match=True)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        control = root / "control.db"
        run(control, args.device)
        history, state = snapshot(control, 2)
        for mode, fault, expected_slots in [
            ("checkpoint", "0:slot:5", list(range(8))),
            ("journal", "0:slot:5", [6, 7]),
            ("journal", "0:before-commit", []),
            ("journal", "0:during-commit", []),
            ("journal", "0:after-commit", []),
        ]:
            path = root / (mode + fault.replace(":", "-") + ".db")
            first = run(path, args.device, mode, fault)
            resumed = run(path, args.device, mode)
            actual = sample_slots(resumed, 0)
            check_equal(actual, expected_slots, fault)
            recovered_history, recovered_state = snapshot(path, 2)
            check_equal(recovered_history, history, "training history")
            assert_exact(state, recovered_state)
            commit = next(e for e in resumed if e["event"] == "commit")
            group = next(e for e in resumed if e["event"] == "group")
            print(json.dumps(dict(mode=mode, fault=fault, regenerated_slots=actual,
                                  total_samples=sum(e["event"] == "sample" for e in first + resumed),
                                  next_committed_version=commit["version"],
                                  group_to_commit_seconds=round(commit["elapsed"] - group["elapsed"], 6),
                                  restart_to_commit_seconds=round(commit["elapsed"], 3),
                                  exact_state_match=True)), flush=True)
        check_repeated_crash(root, args.device, history, state)


if __name__ == "__main__":
    main()
