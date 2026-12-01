"""Single-worker, crash-recoverable GRPO on modular addition."""
import argparse
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import time

import torch
from torch import nn


class RunConfigurationError(ValueError):
    """The requested settings are incompatible with the persisted run."""


def pack(policy, optimizer):
    buf = io.BytesIO()
    torch.save({"policy": policy.state_dict(), "optimizer": optimizer.state_dict()}, buf)
    return buf.getvalue()


def seed_for(seed, version, slot):
    digest = hashlib.sha256(f"{seed}/{version}/{slot}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def event(kind, **fields):
    print(json.dumps({"event": kind, **fields}), flush=True)


def train(db, args):
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    # One answer token in [0, 4] for (a + b) mod 5.
    policy = nn.Sequential(nn.Embedding(5, 16), nn.Flatten(1), nn.Linear(32, 5)).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)
    config = json.dumps([1, args.seed, args.group_size, args.mode, args.device, str(torch.__version__)])
    db.executescript("""
        CREATE TABLE IF NOT EXISTS state (
            id INTEGER PRIMARY KEY CHECK(id=1), config TEXT, version INTEGER, checkpoint BLOB);
        CREATE TABLE IF NOT EXISTS rollout (
            version INTEGER, slot INTEGER, answer INTEGER, reward REAL, old_logp REAL,
            PRIMARY KEY(version,slot));
        CREATE TABLE IF NOT EXISTS history (
            version INTEGER PRIMARY KEY, prompt TEXT, samples TEXT, advantages TEXT);
    """)
    row = db.execute("SELECT config,version,checkpoint FROM state").fetchone()
    if row is None:
        with db:
            db.execute("INSERT INTO state VALUES(1,?,0,?)", (config, pack(policy, optimizer)))
        version = 0
    else:
        saved_config, version, blob = row
        if saved_config != config:
            raise RunConfigurationError("Run configuration changed. Use the original settings or a new database.")
        if args.crash:
            group, point, *slot = args.crash.split(":")
            if int(group) < version:
                raise RunConfigurationError("The requested crash group is already committed.")
            if point == "slot" and db.execute(
                "SELECT 1 FROM rollout WHERE version=? AND slot=?", (int(group), int(slot[0]))
            ).fetchone():
                raise RunConfigurationError("The requested crash slot is already durable.")
        state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        policy.load_state_dict(state["policy"])
        optimizer.load_state_dict(state["optimizer"])

    while version < args.steps:
        a, b = divmod((version * 7 + args.seed) % 25, 5)
        prompt = torch.tensor([[a, b]], device=device)
        with torch.no_grad():
            old_dist = policy(prompt)[0].log_softmax(0)
        samples = {i: (answer, reward, logp) for i, answer, reward, logp in db.execute(
            "SELECT slot,answer,reward,old_logp FROM rollout WHERE version=?", (version,))}
        event("group", version=version, reused=len(samples))
        for slot in range(args.group_size):
            if slot in samples:
                continue
            start = time.perf_counter()
            rng = torch.Generator(device=device).manual_seed(seed_for(args.seed, version, slot))
            answer = int(torch.multinomial(old_dist.exp(), 1, generator=rng).item())
            sample = (answer, float(answer == (a + b) % 5), old_dist[answer].item())
            if args.mode == "journal":
                with db:
                    db.execute("INSERT INTO rollout VALUES(?,?,?,?,?)", (version, slot, *sample))
            samples[slot] = sample
            event("sample", version=version, slot=slot, seconds=time.perf_counter()-start)
            if args.crash == f"{version}:slot:{slot}":
                os._exit(86)

        ordered = [samples[i] for i in range(args.group_size)]
        answers, rewards, old_logps = zip(*ordered)
        actions = torch.tensor(answers, device=device)
        r = torch.tensor(rewards, device=device)
        advantages = (r - r.mean()) / (r.std(unbiased=False) + 1e-4)
        behavior = torch.tensor(old_logps, device=device)
        # Two optimization passes over the frozen on-policy group (beta=0).
        for _ in range(2):
            logps = policy(prompt)[0].log_softmax(0)[actions]
            ratio = (logps - behavior).exp()
            loss = -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if args.crash == f"{version}:before-commit":
            os._exit(86)
        with db:
            db.execute("UPDATE state SET version=?, checkpoint=? WHERE id=1",
                       (version + 1, pack(policy, optimizer)))
            db.execute("INSERT INTO history VALUES(?,?,?,?)",
                       (version, json.dumps([a,b]), json.dumps(ordered), json.dumps(advantages.tolist())))
            db.execute("DELETE FROM rollout WHERE version=?", (version,))
            if args.crash == f"{version}:during-commit":
                os._exit(86)
        event("commit", version=version + 1)
        if args.crash == f"{version}:after-commit":
            os._exit(86)
        version += 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3, help="Target number of committed groups")
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--mode", choices=["journal", "checkpoint"], default="journal")
    p.add_argument("--crash", metavar="GROUP:POINT", help=(
        "Interrupt at GROUP:slot:SLOT, GROUP:before-commit, "
        "GROUP:during-commit or GROUP:after-commit (zero-based indices)"
    ))
    args = p.parse_args()
    if args.group_size < 2 or args.steps < 1:
        p.error("group-size must be >= 2 and steps >= 1")
    if args.crash is not None:
        match = re.fullmatch(r"(0|[1-9][0-9]*):(?:slot:(0|[1-9][0-9]*)|(?:before|during|after)-commit)", args.crash)
        if match is None:
            p.error("invalid --crash point (see --help)")
        group, slot = match.groups()
        if int(group) >= args.steps or (slot is not None and int(slot) >= args.group_size):
            p.error("--crash group or slot is outside the requested training range")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    path = args.db.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # A separate OS-backed SQLite writer lock spans sampling and training.
    # Process death releases it even when the journal itself has no open transaction.
    with closing(sqlite3.connect(str(path) + ".lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_BUSY:
                p.exit(1, f"Another trainer holds the run lock for {path}.\n")
            raise
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA synchronous=FULL")
            try:
                train(db, args)
            except RunConfigurationError as exc:
                p.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
