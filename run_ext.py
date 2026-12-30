"""Convergence-fairness extension: continue UJI CR-HNSGA-II and Unrepaired NSGA-II from G=100 to G=200.
Resuming from checkpoints preserves the RNG stream, so results equal a single 200-generation run."""
import os, pickle, sys, time
sys.path.insert(0, "/home/claude/work")
import crh
from cfgs import CFG, RESDIR
TIME_BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0
t0 = time.time()
prob = pickle.load(open("/home/claude/work/problems/UJIIndoorLoc.pkl", "rb"))
jobs = [(m, s) for m in ["Unrepaired NSGA-II", "CR-HNSGA-II"] for s in [1, 2, 3, 4, 5]]
done = 0
for m, s in jobs:
    cp = crh._checkpoint_path(RESDIR + "/ckpt", "UJIIndoorLoc", m, s)
    if os.path.exists(cp) and pickle.load(open(cp, "rb"))["gen"] >= CFG["G"]:
        done += 1
        continue
    if time.time() - t0 > TIME_BUDGET:
        break
    r = crh.run_method(prob, CFG, m, s, RESDIR + "/ckpt", time_budget=max(5.0, TIME_BUDGET - (time.time() - t0)),
                       t_start=time.time(), verbose=False)
    if r["done"]:
        done += 1
        print(f"done {m} seed {s} ({time.time() - t0:.0f}s)", flush=True)
print(f"STATUS: {done}/{len(jobs)} extended runs complete", flush=True)
