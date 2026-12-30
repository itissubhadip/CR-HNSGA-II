"""Convergence-fairness table: UJI CR-HNSGA-II vs unrepaired NSGA-II at G=100 and G=200 (same seeds)."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/work")
R = {"G=100": "/home/claude/work/results/B", "G=200": "/home/claude/work/results/B200"}
rows = []
for gl, root in R.items():
    for m in ["CR-HNSGA-II", "Unrepaired NSGA-II"]:
        for B in [160, 640, 1280, 2560]:
            vals = []
            for s in [1, 2, 3, 4, 5]:
                fn = f"{root}/eval/UJIIndoorLoc__{m.replace(' ', '_')}__s{s}.json"
                d = json.load(open(fn))
                r = [x for x in d["rows"] if x.get("kind") == "budget" and x["B"] == B and x["feasible"]]
                if r:
                    vals.append(r[0]["rmse"])
            rows.append(dict(generations=gl, method=m, budget=B, n=len(vals),
                             mean=np.mean(vals) if vals else np.nan,
                             sd=np.std(vals, ddof=1) if len(vals) > 1 else np.nan))
df = pd.DataFrame(rows)
df.to_csv("/home/claude/work/results/B/analysis/robustness_G200.csv", index=False)
print(df.round(2).to_string(index=False))
