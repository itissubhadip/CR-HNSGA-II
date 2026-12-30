"""Held-out evaluation of every method, seed and privacy budget.

Selection is done only on validation objectives. The official test file is touched once
per selected policy, using the full 80% reference database (Dtrain) as the WkNN store.
Results are cached per (problem, method, seed) as JSON so the stage is resumable.
"""
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, "/home/claude/work")
import crh  # noqa: E402
import cfgs  # noqa: E402

CKPT = cfgs.RESDIR + "/ckpt"
EVAL = cfgs.RESDIR + "/eval"
os.makedirs(EVAL, exist_ok=True)
R_TEST = 5
B_SEL = [10, 20, 40, 80, 160, 320, 640, 1280, 2560]  # budget grid for evolutionary methods
B_BASE = [10, 20, 40, 80, 160, 320, 640, 1280, 2560] # extended grid for uniform baselines
MAIN = ["CR-HNSGA-II", "Unrepaired NSGA-II", "WS-GA", "CR-HMOEA/D"]
ABL = ["CR-HNSGA-II (no repair)"]
PROBLEMS = ["UJIIndoorLoc", "SOD-CETC331", "SOD-HCXY", "SOD-SYL"]
SEEDS = [1, 2, 3, 4, 5]


def _metrics(prob, mask, eps, rng, R, noise=True):
    r = crh.evaluate(prob, prob["train"], prob["test"], mask, eps, rng=rng, R=R, noise=noise)
    return r


def _ws_point(st, cfg):
    S, E, F = st["S"], st["E"], st["F"]
    fit = np.column_stack([F[:, 0] / crh.F1_SCALE, F[:, 1] / cfg.get("f2_scale", crh.F2_SCALE), F[:, 2]]) @ np.asarray(cfg["lam"])
    fit = np.where(F[:, 0] < crh.BIG / 2, fit, np.inf)
    j = int(np.argmin(fit))
    return S[j:j + 1], E[j:j + 1], F[j:j + 1]


def evaluate_method(prob_name, method, seed, cfg, prob):
    st = crh.load_state(prob_name, method, seed, CKPT)
    if method == "WS-GA":
        S, E, F = _ws_point(st, cfg)
    else:
        S, E, F = crh.final_front(st)
    out = dict(problem=prob_name, method=method, seed=seed, gen=int(st["gen"]), rows=[])
    if method in MAIN or method in ABL:
        knee = crh.knee_index(F, cfg.get("f2_scale", crh.F2_SCALE))
        for B in B_SEL:
            sel = crh.select_budget(S, E, F, B)
            if sel is None:
                out["rows"].append(dict(kind="budget", B=B, feasible=False))
                continue
            s, e, fv = sel
            rng = np.random.default_rng(100000 * seed + 1000 * crh.METHOD_ID[method] + B)
            r = _metrics(prob, s.astype(bool), e, rng, R_TEST)
            out["rows"].append(dict(kind="budget", B=B, feasible=True, f2_val=float(fv[1]),
                                    f1_val=float(fv[0]), f3_val=float(fv[2]), **r))
        s, e, fv = S[knee], E[knee], F[knee]
        rng = np.random.default_rng(100000 * seed + 1000 * crh.METHOD_ID[method] + 999)
        r = _metrics(prob, s.astype(bool), e, rng, R_TEST)
        out["rows"].append(dict(kind="knee", B=float(fv[1]), feasible=True, f2_val=float(fv[1]),
                                f1_val=float(fv[0]), f3_val=float(fv[2]), **r))
        # Noise-free ceiling of the same selected mask (isolates the cost of pruning alone)
        r0 = _metrics(prob, s.astype(bool), e, None, 1, noise=False)
        out["rows"].append(dict(kind="knee_noisefree", B=float(fv[1]), feasible=True, **r0))
        out["front_val"] = F.tolist()
        out["front_K"] = S.sum(axis=1).tolist()
    return out


def evaluate_baselines(prob_name, prob):
    M = prob["M"]
    out = dict(problem=prob_name, method="baselines", rows=[])
    full = np.ones(M, dtype=bool)
    r0 = _metrics(prob, full, np.full(M, 1.0), None, 1, noise=False)
    out["rows"].append(dict(kind="nonprivate_full", B=float("inf"), feasible=True, **r0))
    K = max(1, int(round(0.10 * M)))
    topk = np.zeros(M, dtype=bool)
    topk[np.argsort(-prob["mi"], kind="stable")[:K]] = True
    r0 = _metrics(prob, topk, np.full(M, 1.0), None, 1, noise=False)
    out["rows"].append(dict(kind="nonprivate_mitopk", B=float("inf"), feasible=True, **r0))
    for seed in SEEDS:
        for B in B_BASE:
            for kind, (mask, eps) in (("fullap_ldp", crh.full_ap_policy(prob, B)),
                                      ("mitopk_ldp", crh.mi_topk_policy(prob, B, K=K))):
                rng = np.random.default_rng(100000 * seed + (50 if kind == "fullap_ldp" else 51) * 1000 + B)
                r = _metrics(prob, mask, eps, rng, R_TEST)
                out["rows"].append(dict(kind=kind, seed=seed, B=B, feasible=True, **r))
    return out


def run(max_seconds):
    t0 = time.time()
    done = 0
    cfg = cfgs.CFG
    for pn in PROBLEMS:
        prob = None
        jobs = [("baselines", None)] + [(m, s) for m in MAIN for s in SEEDS] + [(m, s) for m in ABL for s in [1, 2, 3]]
        if pn != "UJIIndoorLoc":
            jobs = [j for j in jobs if j[0] != ABL[0]]
        for method, seed in jobs:
            if method == "baselines":
                path = os.path.join(EVAL, f"{pn}__baselines.json")
            else:
                path = os.path.join(EVAL, f"{pn}__{method.replace(' ', '_').replace('/', '-').replace('(', '').replace(')', '')}__s{seed}.json")
            if os.path.exists(path):
                continue
            if time.time() - t0 > max_seconds:
                print(f"STATUS: time budget reached; {done} new evaluations this call", flush=True)
                return
            if prob is None:
                prob = pickle.load(open(f"/home/claude/work/problems/{pn}.pkl", "rb"))
            if method == "baselines":
                res = evaluate_baselines(pn, prob)
            else:
                cp = crh._checkpoint_path(CKPT, pn, method, seed)
                if not os.path.exists(cp):
                    continue
                if crh.load_state(pn, method, seed, CKPT)["gen"] < cfg["G"]:
                    continue
                res = evaluate_method(pn, method, seed, cfg, prob)
            with open(path, "w") as f:
                json.dump(res, f)
            done += 1
            print(f"evaluated {pn} {method} seed={seed}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"STATUS: all evaluations complete; {done} new this call", flush=True)


if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 240.0)
