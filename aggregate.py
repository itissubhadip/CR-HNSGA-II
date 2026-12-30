"""Aggregate held-out results into tables; compute data-free reference predictors."""
import glob
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/work")
import crh  # noqa: E402
import evaluate as E  # noqa: E402

import cfgs  # noqa: E402
OUT = cfgs.RESDIR
PROBLEMS = E.PROBLEMS


def load_eval(pn):
    methods = {}
    for p in glob.glob(os.path.join(OUT, "eval", f"{pn}__*.json")):
        d = json.load(open(p))
        methods.setdefault(d["method"], []).append(d)
    return methods


def data_free_references(prob):
    """Predictions that use no radio data at all: training centroid, and a random training
    reference location per query (mean over 200 draws). Floor/building: majority class."""
    C = prob["train"]["C"]
    Ct = prob["test"]["C"]
    cen = C.mean(axis=0)
    rmse_cent = float(np.sqrt(np.mean(np.sum((Ct - cen) ** 2, axis=1))))
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(200):
        idx = rng.integers(0, len(C), size=len(Ct))
        vals.append(np.sqrt(np.mean(np.sum((Ct - C[idx]) ** 2, axis=1))))
    rmse_rand = float(np.mean(vals))
    ftr = np.bincount(prob["train"]["F"], minlength=prob["NF"]).argmax()
    btr = np.bincount(prob["train"]["B"], minlength=prob["NB"]).argmax()
    floor_maj = 100.0 * np.mean(prob["test"]["F"] == ftr)
    bldg_maj = 100.0 * np.mean(prob["test"]["B"] == btr)
    return dict(centroid_rmse=rmse_cent, random_ref_rmse=rmse_rand,
                floor_majority=float(floor_maj), bldg_majority=float(bldg_maj))


def ms(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return "--"
    if x.size == 1:
        return f"{x[0]:.1f}"
    return f"{x.mean():.1f} $\\pm$ {x.std(ddof=1):.1f}"


def summary_table(pn):
    methods = load_eval(pn)
    rows = []
    for m in E.MAIN + E.ABL:
        if m not in methods:
            continue
        for B in E.B_SEL:
            rm, fl, bl, f2v, f1v, ok = [], [], [], [], [], 0
            n = 0
            for d in methods[m]:
                n += 1
                for r in d["rows"]:
                    if r.get("kind") == "budget" and r["B"] == B:
                        if r["feasible"]:
                            ok += 1
                            rm.append(r["rmse"]); fl.append(r["floor"]); bl.append(r["bldg"])
                            f2v.append(r["f2_val"]); f1v.append(r["f1_val"])
            rows.append(dict(problem=pn, method=m, budget=B, seeds=n, feasible=ok,
                             test_rmse_mean=np.mean(rm) if rm else np.nan,
                             test_rmse_sd=np.std(rm, ddof=1) if len(rm) > 1 else np.nan,
                             floor_mean=np.mean(fl) if fl else np.nan,
                             bldg_mean=np.mean(bl) if bl else np.nan,
                             f2_val_mean=np.mean(f2v) if f2v else np.nan,
                             val_rmse_mean=np.mean(f1v) if f1v else np.nan))
        kn = [r for d in methods[m] for r in d["rows"] if r["kind"] == "knee"]
        kf = [r for d in methods[m] for r in d["rows"] if r["kind"] == "knee_noisefree"]
        if kn:
            rows.append(dict(problem=pn, method=m, budget="knee", seeds=len(kn),
                             feasible=len(kn), test_rmse_mean=np.mean([r["rmse"] for r in kn]),
                             test_rmse_sd=np.std([r["rmse"] for r in kn], ddof=1) if len(kn) > 1 else np.nan,
                             floor_mean=np.mean([r["floor"] for r in kn]),
                             bldg_mean=np.mean([r["bldg"] for r in kn]),
                             f2_val_mean=np.mean([r["f2_val"] for r in kn]),
                             val_rmse_mean=np.mean([r["f1_val"] for r in kn]),
                             noisefree_rmse_mean=np.mean([r["rmse"] for r in kf]),
                             K_mean=np.mean([r["K"] for r in kn])))
    return pd.DataFrame(rows)


def baseline_table(pn):
    p = os.path.join(OUT, "eval", f"{pn}__baselines.json")
    if not os.path.exists(p):
        return None, None
    d = json.load(open(p))
    rows = d["rows"]
    nonpriv = [r for r in rows if r["kind"].startswith("nonprivate")]
    recs = []
    for kind in ["fullap_ldp", "mitopk_ldp"]:
        for B in E.B_BASE:
            vals = [r for r in rows if r["kind"] == kind and r["B"] == B]
            if not vals:
                continue
            recs.append(dict(problem=pn, method=kind, budget=B, seeds=len(vals),
                             test_rmse_mean=np.mean([v["rmse"] for v in vals]),
                             test_rmse_sd=np.std([v["rmse"] for v in vals], ddof=1),
                             floor_mean=np.mean([v["floor"] for v in vals]),
                             bldg_mean=np.mean([v["bldg"] for v in vals])))
    return pd.DataFrame(recs), pd.DataFrame([dict(problem=pn, kind=r["kind"], rmse=r["rmse"],
                                                  floor=r["floor"], bldg=r["bldg"], K=r["K"])
                                             for r in nonpriv])


def main():
    all_sum, all_base, all_np, refs = [], [], [], {}
    for pn in PROBLEMS:
        prob = pickle.load(open(f"/home/claude/work/problems/{pn}.pkl", "rb"))
        refs[pn] = data_free_references(prob)
        s = summary_table(pn)
        all_sum.append(s)
        b, npv = baseline_table(pn)
        if b is not None:
            all_base.append(b)
            all_np.append(npv)
    S = pd.concat(all_sum, ignore_index=True)
    S.to_csv(os.path.join(OUT, "summary_budget_matched.csv"), index=False)
    if all_base:
        pd.concat(all_base, ignore_index=True).to_csv(os.path.join(OUT, "summary_baselines.csv"), index=False)
        pd.concat(all_np, ignore_index=True).to_csv(os.path.join(OUT, "summary_nonprivate.csv"), index=False)
    json.dump(refs, open(os.path.join(OUT, "data_free_references.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("== Data-free references ==")
    for k, v in refs.items():
        print(k, {a: round(b, 1) for a, b in v.items()})
    print("\n== Budget-matched test RMSE (mean over feasible seeds) ==")
    show = S[["problem", "method", "budget", "seeds", "feasible", "test_rmse_mean", "test_rmse_sd",
              "val_rmse_mean", "floor_mean", "bldg_mean", "f2_val_mean"]]
    print(show.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
