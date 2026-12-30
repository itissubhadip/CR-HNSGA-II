"""
crh.py -- Library for the revised CR-HNSGA-II study.

Everything is driven by explicit numpy Generators so that every number in the
paper can be regenerated from the seeds recorded in config.json.
Long runs are checkpointed after every generation so that they can be resumed
across invocations (the execution environment limits each call to a few minutes).
"""
import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

# ----------------------------------------------------------------------------
# Constants fixed by the paper (Section III and Table II)
# ----------------------------------------------------------------------------
R_MIN, R_MAX = -110.0, 0.0      # floor / saturation bounds in dBm
THETA = 0.05                    # normalized detection threshold (= -104.5 dBm)
K_NN = 5                        # WkNN neighbours
BIG = 1e6                       # penalty for invalid / death-penalized policies
F1_SCALE = 300.0                # fixed a-priori scale (m) used inside the optimizer
F2_SCALE = 100.0                # fixed a-priori scale (privacy budget units)
REF_POINT = 1.1                 # hypervolume reference point (normalized space)


# ----------------------------------------------------------------------------
# 1. Data preparation
# ----------------------------------------------------------------------------
def normalize_rss(raw):
    """Map +100 sentinel to r_min, clip to [r_min, r_max] and scale to [0, 1]."""
    v = np.asarray(raw, dtype=np.float64)
    v = np.where((v > 0) | (v < R_MIN), R_MIN, v)
    v = np.clip(v, R_MIN, R_MAX)
    return ((v - R_MIN) / (R_MAX - R_MIN)).astype(np.float32)


def mutual_information(X, C, F, B, cell=10.0, bins=8):
    """Empirical I(X_j; C) between binned RSS of AP j and 10 m x 10 m spatial cells
    (cells are defined jointly by building, floor and planar block)."""
    u = np.floor((C[:, 0] - C[:, 0].min()) / cell).astype(np.int64)
    v = np.floor((C[:, 1] - C[:, 1].min()) / cell).astype(np.int64)
    key = ((B.astype(np.int64) * 100 + F.astype(np.int64)) * 100000 + u) * 100000 + v
    cells = pd.factorize(key)[0]
    edges = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    mi = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        col = X[:, j]
        if col.std() < 1e-7:
            continue
        mi[j] = mutual_info_score(cells, np.digitize(col, edges))
    return mi


def make_problem(name, Xtr_raw, xy_tr, fl_tr, bl_tr, grp_tr,
                 Xte_raw, xy_te, fl_te, bl_te, H,
                 seed=42, n_ref_fit=3000, n_val_fit=600, val_frac=0.2):
    """Build a fully-specified problem instance.

    Validation is a location-grouped split of the official training file (20% of
    the reference locations per building), so validation scans come from locations
    never seen in the reference database. The official held-out file is the test set.
    """
    X = normalize_rss(Xtr_raw)
    Xte = normalize_rss(Xte_raw)
    floors = np.unique(np.r_[fl_tr, fl_te])
    blds = np.unique(np.r_[bl_tr, bl_te])
    fl = np.searchsorted(floors, fl_tr)
    bl = np.searchsorted(blds, bl_tr)
    fl_te_i = np.searchsorted(floors, fl_te)
    bl_te_i = np.searchsorted(blds, bl_te)

    c0 = np.asarray(xy_tr, dtype=np.float64).mean(axis=0)     # centre for float64 precision
    C = np.column_stack([np.asarray(xy_tr, np.float64) - c0, H * fl]).astype(np.float64)
    Cte = np.column_stack([np.asarray(xy_te, np.float64) - c0, H * fl_te_i]).astype(np.float64)

    grp = pd.factorize(pd.Series(grp_tr).astype(str))[0]
    rng = np.random.default_rng(seed)
    is_val = np.zeros(len(X), dtype=bool)
    for b in np.unique(bl):
        gs = np.unique(grp[bl == b])
        k = max(1, int(round(val_frac * len(gs))))
        chosen = rng.choice(gs, size=k, replace=False)
        is_val |= (bl == b) & np.isin(grp, chosen)
    tr = np.flatnonzero(~is_val)
    va = np.flatnonzero(is_val)

    train = dict(X=X[tr], C=C[tr], F=fl[tr], B=bl[tr])
    val = dict(X=X[va], C=C[va], F=fl[va], B=bl[va])
    test = dict(X=Xte, C=Cte, F=fl_te_i, B=bl_te_i)

    r_idx = rng.choice(len(tr), size=min(n_ref_fit, len(tr)), replace=False)
    v_idx = rng.choice(len(va), size=min(n_val_fit, len(va)), replace=False)
    fit_ref = {k: v[r_idx] for k, v in train.items()}
    fit_val = {k: v[v_idx] for k, v in val.items()}

    mi = mutual_information(train["X"], train["C"], train["F"], train["B"])
    V = (train["X"] > THETA).astype(np.float32)

    return dict(name=name, M=X.shape[1], NF=len(floors), NB=len(blds),
                train=train, val=val, test=test, fit_ref=fit_ref, fit_val=fit_val,
                mi=mi, V=V, H=H, n_floor_labels=list(floors), n_bldg_labels=list(blds))


# ----------------------------------------------------------------------------
# 2. Masked WkNN and selective per-channel Laplace perturbation
# ----------------------------------------------------------------------------
def predict(Xq, Xr, Cr, Fr, Br, NF, NB, k=K_NN):
    """Weighted kNN on masked vectors. Xq, Xr already restricted to active channels."""
    qq = np.einsum("ij,ij->i", Xq, Xq)[:, None]
    rr = np.einsum("ij,ij->i", Xr, Xr)[None, :]
    d2 = qq + rr - 2.0 * (Xq @ Xr.T)
    np.maximum(d2, 0.0, out=d2)
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
    dk = np.sqrt(np.take_along_axis(d2, idx, axis=1)).astype(np.float64)
    w = 1.0 / (dk + 1e-6)
    w /= w.sum(axis=1, keepdims=True)
    coords = np.einsum("qk,qkc->qc", w, Cr[idx])
    fv = np.einsum("qk,qkl->ql", w, (Fr[idx][..., None] == np.arange(NF)).astype(np.float64))
    bv = np.einsum("qk,qkl->ql", w, (Br[idx][..., None] == np.arange(NB)).astype(np.float64))
    return coords, fv.argmax(axis=1), bv.argmax(axis=1)


def evaluate(prob, ref, qry, mask, eps, rng=None, R=1, noise=True, block=512):
    """Localization utility of one policy (mask, eps).

    noise=True : each query channel j in S receives Lap(1/eps_j) (Delta_j = 1).
    noise=False: non-private reference (no perturbation); R is ignored.
    Returns mean over R noise draws (and their spread).
    """
    S = np.flatnonzero(mask)
    K = S.size
    Xr = ref["X"][:, S]
    Xq_full = qry["X"][:, S]
    scale = 1.0 / eps[S] if noise else None
    draws = R if noise else 1
    rm, fa, ba = [], [], []
    for _ in range(draws):
        if noise:
            Xq = Xq_full + rng.laplace(0.0, scale, size=Xq_full.shape).astype(np.float32)
        else:
            Xq = Xq_full
        n = len(Xq)
        pc = np.empty((n, 3))
        pf = np.empty(n, dtype=np.int64)
        pb = np.empty(n, dtype=np.int64)
        for s0 in range(0, n, block):
            sl = slice(s0, min(n, s0 + block))
            pc[sl], pf[sl], pb[sl] = predict(Xq[sl], Xr, ref["C"], ref["F"], ref["B"], prob["NF"], prob["NB"])
        err = pc - qry["C"]
        rm.append(np.sqrt(np.mean(np.sum(err * err, axis=1))))
        fa.append(100.0 * np.mean(pf == qry["F"]))
        ba.append(100.0 * np.mean(pb == qry["B"]))
    return dict(rmse=float(np.mean(rm)), rmse_sd=float(np.std(rm)),
                floor=float(np.mean(fa)), bldg=float(np.mean(ba)), K=int(K))


def fitness(prob, s, e, rng, R):
    """Tri-objective vector (f1, f2, f3) of Eqs. (8)-(10), on the fitness subsets."""
    s = np.asarray(s, dtype=np.uint8)
    f2 = float(np.sum(e * s))
    f3 = float(s.sum()) / prob["M"]
    if s.sum() == 0:
        return np.array([BIG, f2, f3])
    res = evaluate(prob, prob["fit_ref"], prob["fit_val"], s.astype(bool), e, rng=rng, R=R)
    return np.array([res["rmse"], f2, f3])


def coverage_ratio(prob, s, k_min):
    """Fraction of reference points with at least k_min visible active APs (Eq. 7)."""
    c = prob["V"] @ s.astype(np.float32)
    return float(np.mean(c >= k_min))


# ----------------------------------------------------------------------------
# 3. CR-HNSGA-II operators
# ----------------------------------------------------------------------------
def repair(prob, s, e, cfg):
    """Greedy coverage-repair operator (Algorithm 1)."""
    s = s.copy().astype(np.uint8)
    e = e.copy()
    V = prob["V"]
    N, M = V.shape
    k_min, tau = cfg["k_min"], cfg["tau"]
    max_unc = int(np.floor((1.0 - tau) * N))
    c = V @ s.astype(np.float32)
    unc = c < k_min
    n_unc = int(unc.sum())
    mi = prob["mi"]
    while n_unc > max_unc and int(s.sum()) < M:
        gain = V[unc].sum(axis=0)                       # sum_{i in U} V_ij
        score = gain * (mi + 1e-4)
        score = np.where(s == 0, score, -np.inf)
        j = int(np.argmax(score))
        if not np.isfinite(score[j]) or gain[j] <= 0:
            break
        active = np.flatnonzero(s)
        s[j] = 1
        if active.size:
            e[j] = np.median(e[active])
        c = c + V[:, j]
        unc = c < k_min
        n_unc = int(unc.sum())
    return s, e


def init_population(prob, cfg, rng, mi_init):
    """Mutual-information stratified initialization (Section V-A) or uniform 50% masks."""
    P, M = cfg["P"], prob["M"]
    if cfg.get("log_eps", False):
        E = 10.0 ** rng.uniform(np.log10(cfg["eps_min"]), np.log10(cfg["eps_max"]), size=(P, M))
    else:
        E = rng.uniform(cfg["eps_min"], cfg["eps_max"], size=(P, M))
    if not mi_init:
        S = (rng.random((P, M)) < 0.5).astype(np.uint8)
        return S, E
    ranks = np.empty(M, dtype=np.int64)
    ranks[np.argsort(-prob["mi"], kind="stable")] = np.arange(M)
    w = (M - ranks).astype(np.float64)
    w /= w.sum()
    rhos = np.linspace(cfg["rho_min"], cfg["rho_max"], P)
    S = np.zeros((P, M), dtype=np.uint8)
    for i in range(P):
        p = np.clip(w * rhos[i] * M, 0.0, 0.95)
        S[i] = rng.random(M) < p
    return S, E


def sbx(p1, p2, lo, hi, rng, eta):
    """Simulated binary crossover, bounded, per-variable with probability 0.5."""
    c1, c2 = p1.copy(), p2.copy()
    m = rng.random(p1.size) < 0.5
    dm = m & (np.abs(p1 - p2) > 1e-12)
    if not dm.any():
        return c1, c2
    y1 = np.minimum(p1[dm], p2[dm])
    y2 = np.maximum(p1[dm], p2[dm])
    u = rng.random(dm.sum())
    b = 1.0 + 2.0 * (y1 - lo) / (y2 - y1)
    a = 2.0 - b ** (-(eta + 1.0))
    bq = np.where(u <= 1.0 / a, (u * a) ** (1.0 / (eta + 1.0)), (1.0 / (2.0 - u * a)) ** (1.0 / (eta + 1.0)))
    x1 = 0.5 * ((y1 + y2) - bq * (y2 - y1))
    b = 1.0 + 2.0 * (hi - y2) / (y2 - y1)
    a = 2.0 - b ** (-(eta + 1.0))
    bq = np.where(u <= 1.0 / a, (u * a) ** (1.0 / (eta + 1.0)), (1.0 / (2.0 - u * a)) ** (1.0 / (eta + 1.0)))
    x2 = 0.5 * ((y1 + y2) + bq * (y2 - y1))
    c1[dm] = np.clip(x1, lo, hi)
    c2[dm] = np.clip(x2, lo, hi)
    return c1, c2


def poly_mutation(x, lo, hi, rng, eta, rate):
    """Polynomial mutation (Deb), each variable mutated with probability `rate`."""
    m = rng.random(x.size) < rate
    if not m.any():
        return x
    out = x.copy()
    xm = out[m]
    d1 = (xm - lo) / (hi - lo)
    d2 = (hi - xm) / (hi - lo)
    u = rng.random(xm.size)
    pw = 1.0 / (eta + 1.0)
    v1 = 2.0 * u + (1.0 - 2.0 * u) * (1.0 - d1) ** (eta + 1.0)
    dq1 = v1 ** pw - 1.0
    v2 = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (1.0 - d2) ** (eta + 1.0)
    dq2 = 1.0 - v2 ** pw
    dq = np.where(u <= 0.5, dq1, dq2)
    out[m] = np.clip(xm + dq * (hi - lo), lo, hi)
    return out


def vary_pair(s1, e1, s2, e2, rng, cfg, median):
    """Coupled hybrid variation: uniform crossover + bit-flip on masks; SBX + polynomial
    mutation on budgets; median-budget coupling for newly activated channels."""
    M = s1.size
    swap = rng.random(M) < 0.5
    cs1 = np.where(swap, s2, s1).astype(np.uint8)
    cs2 = np.where(swap, s1, s2).astype(np.uint8)
    f1 = rng.random(M) < 1.0 / M
    f2 = rng.random(M) < 1.0 / M
    act1 = (cs1 == 0) & f1
    act2 = (cs2 == 0) & f2
    cs1 = np.where(f1, 1 - cs1, cs1).astype(np.uint8)
    cs2 = np.where(f2, 1 - cs2, cs2).astype(np.uint8)
    if cfg.get("log_eps", False):
        lo, hi = np.log10(cfg["eps_min"]), np.log10(cfg["eps_max"])
        x1, x2 = np.log10(e1), np.log10(e2)
    else:
        lo, hi = cfg["eps_min"], cfg["eps_max"]
        x1, x2 = e1, e2
    c1, c2 = sbx(x1, x2, lo, hi, rng, cfg["eta_c"])
    c1 = poly_mutation(c1, lo, hi, rng, cfg["eta_m"], 1.0 / M)
    c2 = poly_mutation(c2, lo, hi, rng, cfg["eta_m"], 1.0 / M)
    if cfg.get("log_eps", False):
        ce1, ce2 = 10.0 ** c1, 10.0 ** c2
    else:
        ce1, ce2 = c1, c2
    if median:
        for cs, ce, act in ((cs1, ce1, act1), (cs2, ce2, act2)):
            if act.any():
                stable = (cs == 1) & (~act)
                if stable.any():
                    ce[act] = float(np.median(ce[stable]))
    return (cs1, ce1), (cs2, ce2)


# ----------------------------------------------------------------------------
# 4. Multi-objective utilities
# ----------------------------------------------------------------------------
def nd_sort(F):
    """Fast non-dominated sort (minimization). Returns list of index arrays."""
    le = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    lt = (F[:, None, :] < F[None, :, :]).any(axis=2)
    dom = le & lt                       # dom[p, q]: p dominates q
    cnt = dom.sum(axis=0).astype(np.int64)
    assigned = np.zeros(F.shape[0], dtype=bool)
    fronts = []
    cur = np.flatnonzero(cnt == 0)
    while cur.size:
        fronts.append(cur)
        assigned[cur] = True
        cnt = cnt - dom[cur].sum(axis=0)
        cur = np.flatnonzero((cnt == 0) & (~assigned))
    return fronts


def crowding(F):
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        o = np.argsort(F[:, j], kind="stable")
        d[o[0]] = np.inf
        d[o[-1]] = np.inf
        span = F[o[-1], j] - F[o[0], j]
        if span <= 0:
            continue
        d[o[1:-1]] += (F[o[2:], j] - F[o[:-2], j]) / span
    return d


def nondominated(F):
    fr = nd_sort(F)[0]
    return fr


def hv2d(P, ref):
    P = P[(P[:, 0] < ref[0]) & (P[:, 1] < ref[1])]
    if P.shape[0] == 0:
        return 0.0
    P = P[np.argsort(P[:, 0], kind="stable")]
    nd = []
    best = np.inf
    for x, y in P:
        if y < best:
            nd.append((x, y))
            best = y
    area = 0.0
    for i, (x, y) in enumerate(nd):
        xn = nd[i + 1][0] if i + 1 < len(nd) else ref[0]
        area += (xn - x) * (ref[1] - y)
    return float(area)


def hypervolume3d(Z, ref=(REF_POINT, REF_POINT, REF_POINT)):
    """Exact 3-D hypervolume (minimization) by slicing along the third objective."""
    Z = np.asarray(Z, dtype=np.float64)
    Z = Z[np.all(Z < np.asarray(ref), axis=1)]
    if Z.shape[0] == 0:
        return 0.0
    Z = Z[np.argsort(Z[:, 2], kind="stable")]
    hv = 0.0
    for i in range(Z.shape[0]):
        z_next = Z[i + 1, 2] if i + 1 < Z.shape[0] else ref[2]
        dz = z_next - Z[i, 2]
        if dz > 0:
            hv += dz * hv2d(Z[: i + 1, :2], (ref[0], ref[1]))
    return float(hv)


def igd(front, reference):
    if len(front) == 0:
        return float("inf")
    d = np.linalg.norm(reference[:, None, :] - front[None, :, :], axis=2)
    return float(np.mean(np.min(d, axis=1)))


def knee_index(F, f2_scale=F2_SCALE):
    """Minimum distance to the utopia point in the fixed normalized space."""
    Fn = np.column_stack([F[:, 0] / F1_SCALE, F[:, 1] / f2_scale, F[:, 2]])
    valid = F[:, 0] < BIG / 2
    d = np.linalg.norm(Fn, axis=1)
    d[~valid] = np.inf
    return int(np.argmin(d))


# ----------------------------------------------------------------------------
# 5. Engines: CR-HNSGA-II, ablations, unrepaired NSGA-II, WS-GA, CR-HMOEA/D
# ----------------------------------------------------------------------------
METHODS = {
    # name: (mi_init, median_coupling, repair, death_penalty, engine)
    "CR-HNSGA-II": (True, True, True, False, "nsga"),
    "Unrepaired NSGA-II": (False, False, False, True, "nsga"),
    "CR-HNSGA-II (no repair)": (True, True, False, True, "nsga"),
    "WS-GA": (True, True, True, False, "ws"),
    "CR-HMOEA/D": (True, True, True, False, "moead"),
}
METHOD_ID = {m: i + 1 for i, m in enumerate(METHODS)}


def _eval_one(prob, cfg, rng, s, e, death):
    f2 = float(np.sum(e * s))
    f3 = float(s.sum()) / prob["M"]
    if death and coverage_ratio(prob, s, cfg["k_min"]) < cfg["tau"]:
        return np.array([BIG, f2, f3])
    return fitness(prob, s, e, rng, cfg["R_fit"])


def _initial_state(prob, cfg, rng, method):
    mi_init, median, repair_on, death, engine = METHODS[method]
    S, E = init_population(prob, cfg, rng, mi_init)
    if repair_on:
        for i in range(S.shape[0]):
            S[i], E[i] = repair(prob, S[i], E[i], cfg)
    F = np.array([_eval_one(prob, cfg, rng, S[i], E[i], death) for i in range(S.shape[0])])
    return dict(gen=0, S=S, E=E, F=F, hist=[])


def _nsga_generation(st, prob, cfg, rng, method):
    mi_init, median, repair_on, death, _ = METHODS[method]
    S, E, F = st["S"], st["E"], st["F"]
    P = S.shape[0]
    fronts = nd_sort(F)
    rank = np.empty(P, dtype=np.int64)
    crowd = np.empty(P)
    for r, fr in enumerate(fronts):
        rank[fr] = r
        crowd[fr] = crowding(F[fr])

    def tournament():
        a, b = rng.integers(0, P, size=2)
        if rank[a] != rank[b]:
            return a if rank[a] < rank[b] else b
        return a if crowd[a] >= crowd[b] else b

    So, Eo = [], []
    for _ in range((P + 1) // 2):
        p1, p2 = tournament(), tournament()
        for cs, ce in vary_pair(S[p1], E[p1], S[p2], E[p2], rng, cfg, median):
            if repair_on:
                cs, ce = repair(prob, cs, ce, cfg)
            So.append(cs)
            Eo.append(ce)
    So = np.array(So[:P], dtype=np.uint8)
    Eo = np.array(Eo[:P])
    Fo = np.array([_eval_one(prob, cfg, rng, So[i], Eo[i], death) for i in range(P)])

    Sc = np.vstack([S, So])
    Ec = np.vstack([E, Eo])
    Fc = np.vstack([F, Fo])
    keep = []
    for fr in nd_sort(Fc):
        if len(keep) + len(fr) <= P:
            keep.extend(fr.tolist())
        else:
            cd = crowding(Fc[fr])
            order = fr[np.argsort(-cd, kind="stable")]
            keep.extend(order[: P - len(keep)].tolist())
            break
        if len(keep) == P:
            break
    keep = np.array(keep)
    return dict(S=Sc[keep], E=Ec[keep], F=Fc[keep])


def _ws_generation(st, prob, cfg, rng, method):
    mi_init, median, repair_on, death, _ = METHODS[method]
    S, E, F = st["S"], st["E"], st["F"]
    P = S.shape[0]
    lam = np.asarray(cfg["lam"])
    f2s = cfg.get("f2_scale", F2_SCALE)
    fit = np.column_stack([F[:, 0] / F1_SCALE, F[:, 1] / f2s, F[:, 2]]) @ lam

    def tournament():
        a, b = rng.integers(0, P, size=2)
        return a if fit[a] <= fit[b] else b

    So, Eo = [], []
    for _ in range((P + 1) // 2):
        p1, p2 = tournament(), tournament()
        for cs, ce in vary_pair(S[p1], E[p1], S[p2], E[p2], rng, cfg, median):
            cs, ce = repair(prob, cs, ce, cfg)
            So.append(cs)
            Eo.append(ce)
    So = np.array(So[:P], dtype=np.uint8)
    Eo = np.array(Eo[:P])
    Fo = np.array([_eval_one(prob, cfg, rng, So[i], Eo[i], False) for i in range(P)])
    Sc = np.vstack([S, So])
    Ec = np.vstack([E, Eo])
    Fc = np.vstack([F, Fo])
    fc = np.column_stack([Fc[:, 0] / F1_SCALE, Fc[:, 1] / f2s, Fc[:, 2]]) @ lam
    keep = np.argsort(fc, kind="stable")[:P]
    return dict(S=Sc[keep], E=Ec[keep], F=Fc[keep])


def _moead_weights(H=12):
    w = []
    for i in range(H + 1):
        for j in range(H + 1 - i):
            w.append([i / H, j / H, (H - i - j) / H])
    return np.maximum(np.array(w, dtype=np.float64), 1e-4)


def _moead_generation(st, prob, cfg, rng, method):
    mi_init, median, repair_on, death, _ = METHODS[method]
    W = st["W"]
    B = st["B"]
    z = st["z"]
    S, E, F = st["S"], st["E"], st["F"]
    P = S.shape[0]
    scale = np.array([F1_SCALE, cfg.get("f2_scale", F2_SCALE), 1.0])

    def g(f, w):
        return float(np.max(w * np.abs(f / scale - z)))

    for i in range(P):
        p1, p2 = rng.choice(B[i], size=2, replace=False)
        (cs, ce), _ = vary_pair(S[p1], E[p1], S[p2], E[p2], rng, cfg, median)
        cs, ce = repair(prob, cs, ce, cfg)
        fc = _eval_one(prob, cfg, rng, cs, ce, False)
        z = np.minimum(z, fc / scale)
        replaced = 0
        for j in B[i]:
            if g(fc, W[j]) <= g(F[j], W[j]):
                S[j], E[j], F[j] = cs, ce, fc
                replaced += 1
                if replaced >= 2:
                    break
    st["z"] = z
    return st


def _moead_state(prob, cfg, rng, method):
    W = _moead_weights(cfg["H_dd"])
    P = W.shape[0]
    if cfg["P"] != P:
        raise ValueError(f"population size P={cfg['P']} must equal number of Das-Dennis vectors {P}")
    st = _initial_state(prob, cfg, rng, method)
    dist = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
    B = np.argsort(dist, axis=1)[:, : cfg["T"]]
    scale = np.array([F1_SCALE, cfg.get("f2_scale", F2_SCALE), 1.0])
    z = np.min(st["F"] / scale, axis=0)
    st.update(W=W, B=B, z=z)
    return st


def _checkpoint_path(outdir, prob_name, method, seed):
    safe = method.replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "")
    return os.path.join(outdir, f"{prob_name}__{safe}__s{seed}.pkl")


def run_method(prob, cfg, method, seed, outdir, time_budget=240.0, t_start=None, verbose=True):
    """Run (or resume) one evolutionary method for one seed.

    Returns a status dict. The run is complete when gen == cfg['G'].
    """
    os.makedirs(outdir, exist_ok=True)
    t_start = time.time() if t_start is None else t_start
    path = _checkpoint_path(outdir, prob["name"], method, seed)
    engine = METHODS[method][4]
    if os.path.exists(path):
        with open(path, "rb") as f:
            st = pickle.load(f)
        rng = np.random.default_rng()
        rng.bit_generator.state = st["rng_state"]
    else:
        rng = np.random.default_rng(1000 * seed + METHOD_ID[method])
        if engine == "moead":
            st = _moead_state(prob, cfg, rng, method)
        else:
            st = _initial_state(prob, cfg, rng, method)
        st["rng_state"] = rng.bit_generator.state
        with open(path, "wb") as f:
            pickle.dump(st, f)

    while st["gen"] < cfg["G"]:
        if time.time() - t_start > time_budget:
            break
        t0 = time.time()
        if engine == "nsga":
            new = _nsga_generation(st, prob, cfg, rng, method)
            st.update(new)
        elif engine == "ws":
            new = _ws_generation(st, prob, cfg, rng, method)
            st.update(new)
        else:
            _moead_generation(st, prob, cfg, rng, method)   # updates st in place
        st["gen"] += 1
        fr = nd_sort(st["F"])[0]
        st["hist"].append(st["F"][fr].copy())
        st["rng_state"] = rng.bit_generator.state
        with open(path, "wb") as f:
            pickle.dump(st, f)
        if verbose:
            print(f"  {method:26s} seed {seed}  gen {st['gen']:4d}/{cfg['G']}  "
                  f"front={len(fr):3d}  {time.time() - t0:5.2f}s/gen", flush=True)
    done = st["gen"] >= cfg["G"]
    return dict(done=done, gen=st["gen"], path=path)


def load_state(prob_name, method, seed, outdir):
    path = _checkpoint_path(outdir, prob_name, method, seed)
    with open(path, "rb") as f:
        return pickle.load(f)


def final_front(st):
    """Non-dominated set of the final population (validation objectives)."""
    F = st["F"]
    fr = nd_sort(F)[0]
    fr = fr[F[fr, 0] < BIG / 2]
    return st["S"][fr], st["E"][fr], F[fr]


# ----------------------------------------------------------------------------
# 6. Baseline policies
# ----------------------------------------------------------------------------
def full_ap_policy(prob, eps_total):
    M = prob["M"]
    mask = np.ones(M, dtype=bool)
    eps = np.full(M, eps_total / M)
    return mask, eps


def mi_topk_policy(prob, eps_total, K=52):
    M = prob["M"]
    mask = np.zeros(M, dtype=bool)
    mask[np.argsort(-prob["mi"], kind="stable")[:K]] = True
    eps = np.full(M, eps_total / K)
    return mask, eps


def select_budget(S, E, F, budget):
    """From a validation front, the policy with the lowest validation RMSE among those
    whose privacy loss does not exceed `budget`. Returns None if none exists."""
    ok = np.flatnonzero(F[:, 1] <= budget + 1e-9)
    if ok.size == 0:
        return None
    j = ok[np.argmin(F[ok, 0])]
    return S[j], E[j], F[j]
