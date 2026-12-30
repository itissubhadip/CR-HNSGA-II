"""Resumable experiment queue. Each invocation runs for at most TIME_BUDGET seconds
and stops cleanly at a generation boundary; re-invoking continues from checkpoints."""
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, "/home/claude/work")
import crh  # noqa: E402
from cfgs import CFG, RESDIR  # noqa: E402

RES = RESDIR + "/ckpt"
os.makedirs(RES, exist_ok=True)
TIME_BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0


MAIN = ["CR-HNSGA-II", "Unrepaired NSGA-II", "WS-GA", "CR-HMOEA/D"]
ABL = ["CR-HNSGA-II (no repair)"]

JOBS = []
for s in [1, 2, 3, 4, 5]:                       # UJI: five seeds, all main methods
    for m in MAIN:
        JOBS.append(("UJIIndoorLoc", m, s))
for name, seeds in [("SOD-CETC331", [1, 2, 3, 4, 5]), ("SOD-HCXY", [1, 2, 3]), ("SOD-SYL", [1, 2, 3])]:
    for s in seeds:                              # SOD: 5 seeds (CETC331) / 3 seeds (HCXY, SYL)
        for m in MAIN:
            JOBS.append((name, m, s))
for s in [1, 2, 3]:                              # ablation: CR-HNSGA-II without repair
    JOBS.append(("UJIIndoorLoc", ABL[0], s))

with open(RESDIR + "/config.json", "w") as f:
    json.dump(dict(CFG=CFG, MAIN=MAIN, ABL=ABL), f, indent=2)

t0 = time.time()
probs = {}
pending = 0
finished = 0
for (name, m, s) in JOBS:
    path = crh._checkpoint_path(RES, name, m, s)
    if os.path.exists(path):
        with open(path, "rb") as fh:
            st = pickle.load(fh)
        if st["gen"] >= CFG["G"]:
            finished += 1
            continue
    pending += 1
    if time.time() - t0 > TIME_BUDGET:
        continue
    if name not in probs:
        with open(f"/home/claude/work/problems/{name}.pkl", "rb") as fh:
            probs[name] = pickle.load(fh)
    res = crh.run_method(probs[name], CFG, m, s, RES, time_budget=max(5.0, TIME_BUDGET - (time.time() - t0)),
                         t_start=time.time(), verbose=False)
    if res["done"]:
        finished += 1
        print(f"done  {name:14s} {m:26s} seed {s}  ({time.time() - t0:.0f}s into call)", flush=True)

total = len(JOBS)
print(f"STATUS: {finished}/{total} runs complete; call elapsed {time.time() - t0:.0f}s", flush=True)
