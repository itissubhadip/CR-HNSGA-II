"""Analysis for the revised paper (Config B = revised search space; Config A = paper spec)."""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/home/claude/work")
import crh  # noqa: E402
import evaluate as E  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

W = "/home/claude/work"
RB, RA = f"{W}/results/B", f"{W}/results/A"
FIG = f"{W}/figs"
os.makedirs(FIG, exist_ok=True)
os.makedirs(f"{RB}/analysis", exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
MAIN = E.MAIN
ABL = E.ABL
COL = {"CR-HNSGA-II": "#1f4e9c", "Unrepaired NSGA-II": "#c0392b", "WS-GA": "#7f8c8d",
       "CR-HMOEA/D": "#16a085", "CR-HNSGA-II (no repair)": "#8e44ad",
       "fullap_ldp": "#d35400", "mitopk_ldp": "#27ae60"}
LAB = {"CR-HNSGA-II": "CR-HNSGA-II", "Unrepaired NSGA-II": "Unrepaired NSGA-II", "WS-GA": "WS-GA",
       "CR-HMOEA/D": "CR-HMOEA/D", "CR-HNSGA-II (no repair)": "CR-HNSGA-II, no repair",
       "fullap_ldp": "Full-AP uniform LDP", "mitopk_ldp": "MI-Top-52 uniform LDP"}


def fronts_for(pn, method, seeds, R):
    out = {}
    for s in seeds:
        st = crh.load_state(pn, method, s, f"{R}/ckpt")
        if method == "WS-GA":
            cfg = json.load(open(f"{R}/config.json"))["CFG"]
            lam = np.asarray(cfg["lam"])
            F = st["F"]
            fit = np.column_stack([F[:, 0] / crh.F1_SCALE, F[:, 1] / cfg.get("f2_scale", crh.F2_SCALE), F[:, 2]]) @ lam
            fit = np.where(F[:, 0] < crh.BIG / 2, fit, np.inf)
            j = int(np.argmin(fit))
            out[s] = dict(F=F[j:j + 1], hist=[st["F"][j:j + 1]] * len(st["hist"]))
        else:
            S, Ev, Fv = crh.final_front(st)
            out[s] = dict(F=Fv, hist=[h[h[:, 0] < crh.BIG / 2] for h in st["hist"]])
    return out


def pareto_quality(pn, R, methods, seeds_map):
    allF = []
    data = {}
    for m in methods:
        data[m] = fronts_for(pn, m, seeds_map[m], R)
        for s in data[m]:
            allF.append(data[m][s]["F"])
    U = np.vstack(allF)
    ideal, nadir = U.min(0), U.max(0)
    span = np.where(nadir - ideal > 0, nadir - ideal, 1.0)
    norm = lambda X: (X - ideal) / span  # noqa: E731
    Ud = np.vstack([norm(a) for a in allF])
    ref_set = Ud[crh.nd_sort(Ud)[0]]
    rows, conv = [], {}
    for m in methods:
        hvs, igds = [], []
        for s in data[m]:
            Z = norm(data[m][s]["F"])
            hvs.append(crh.hypervolume3d(Z))
            igds.append(crh.igd(Z, ref_set))
        rows.append(dict(problem=pn, config=os.path.basename(R), method=m, seeds=len(hvs),
                         HV_mean=np.mean(hvs), HV_sd=np.std(hvs, ddof=1) if len(hvs) > 1 else np.nan,
                         IGD_mean=np.mean(igds), IGD_sd=np.std(igds, ddof=1) if len(igds) > 1 else np.nan))
        G = min(len(data[m][s]["hist"]) for s in data[m])
        curve = []
        for g in range(G):
            vals = [crh.hypervolume3d(norm(data[m][s]["hist"][g])) for s in data[m]]
            curve.append((np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0.0))
        conv[m] = np.array(curve)
    return pd.DataFrame(rows), conv


def welch_table(pn, R, budgets, methods, seeds_map, ref="CR-HNSGA-II"):
    rows = []
    res = {}
    for m in methods:
        res[m] = {}
        for B in budgets:
            vals = []
            for s in seeds_map[m]:
                d = json.load(open(f"{R}/eval/{pn}__{m.replace(' ', '_').replace('/', '-').replace('(', '').replace(')', '')}__s{s}.json"))
                r = [x for x in d["rows"] if x.get("kind") == "budget" and x["B"] == B]
                if r and r[0]["feasible"]:
                    vals.append(r[0]["rmse"])
            res[m][B] = vals
    for B in budgets:
        a = res[ref][B]
        for m in methods:
            if m == ref:
                continue
            b = res[m][B]
            if len(a) > 1 and len(b) > 1:
                t, p = stats.ttest_ind(a, b, equal_var=False)
                rows.append(dict(problem=pn, budget=B, comparison=f"{ref} vs {m}",
                                 mean_CR=np.mean(a), mean_other=np.mean(b), diff=np.mean(a) - np.mean(b),
                                 n_CR=len(a), n_other=len(b), welch_p=p))
    return pd.DataFrame(rows)


def mc_theorem2():
    """Monte Carlo check of Eq. (14) and Eq. (15) with Lap(Delta/eps) noise."""
    rng = np.random.default_rng(7)
    rows = []
    for trial in range(3):
        M = 40
        K = 12
        mask = np.zeros(M, bool)
        mask[rng.choice(M, K, replace=False)] = True
        eps = np.where(mask, rng.uniform(0.3, 3.0, M), 0.0)
        x = rng.random(M)
        xr = rng.random(M)
        S = np.flatnonzero(mask)
        d2 = np.sum((x[S] - xr[S]) ** 2)
        b = 1.0 / eps[S]
        bias_th = 2 * np.sum(b ** 2)
        var_th = np.sum(8 * (x[S] - xr[S]) ** 2 * b ** 2 + 20 * b ** 4)
        n = 400000
        eta = rng.laplace(0.0, b, size=(n, K))
        dist = np.sum((x[S] - xr[S] + eta) ** 2, axis=1)
        rows.append(dict(trial=trial, K=K, bias_mc=float(dist.mean() - d2), bias_theory=float(bias_th),
                         var_mc=float(dist.var()), var_theory=float(var_th)))
    return pd.DataFrame(rows)


def corollary_check():
    rows = []
    for K, M in [(52, 520), (83, 520), (26, 52), (12, 46)]:
        E_tot = 10.0
        BK = 2 * K ** 3 / E_tot ** 2
        BM = 2 * M ** 3 / E_tot ** 2
        rows.append(dict(K=K, M=M, ratio_bias=BK / BM, cube=(K / M) ** 3))
    return pd.DataFrame(rows)


def top1_preservation(pn="UJIIndoorLoc", Ks=(13, 26, 52, 104, 208), Es=(10, 40, 160), draws=3):
    """Fraction of test queries whose nearest reference is unchanged by one Laplace draw,
    for MI-ranked masks with equal per-channel allocation of total budget E.
    Theory (corrected): the ranking-relevant signal-to-noise ratio scales as E / sqrt(K)."""
    import pickle as pk
    prob = pk.load(open(f"{W}/problems/{pn}.pkl", "rb"))
    order = np.argsort(-prob["mi"], kind="stable")
    ref, qry = prob["train"], prob["test"]
    rows = []
    for K in Ks:
        S = order[:K]
        Xr = ref["X"][:, S]
        Xq = qry["X"][:, S]
        rr = np.einsum("ij,ij->i", Xr, Xr)[None, :]
        clean = np.argmin(rr - 2 * Xq @ Xr.T + np.einsum("ij,ij->i", Xq, Xq)[:, None], axis=1)
        for Etot in Es:
            epsj = Etot / K
            hits = []
            rng = np.random.default_rng(K * 1000 + int(Etot))
            for _ in range(draws):
                Xn = Xq + rng.laplace(0.0, 1.0 / epsj, size=Xq.shape).astype(np.float32)
                noisy = np.argmin(rr - 2 * Xn @ Xr.T + np.einsum("ij,ij->i", Xn, Xn)[:, None], axis=1)
                hits.append(np.mean(noisy == clean))
            rows.append(dict(K=K, E_total=Etot, snr_proxy=Etot / np.sqrt(K), top1_preserved=np.mean(hits),
                             top1_sd=np.std(hits, ddof=1)))
    return pd.DataFrame(rows)


def fig_privacy_utility(problem, budgets_lbl, out, refs, npv, mi_label="MI-Top-52 uniform LDP"):
    fig, ax = plt.subplots(figsize=(3.45, 3.6))
    b = pd.read_csv(f"{RB}/summary_budget_matched.csv")
    bb = pd.read_csv(f"{RB}/summary_baselines.csv")
    for m in MAIN + ABL:
        x = b[(b.problem == problem) & (b.method == m)]
        x = x[pd.to_numeric(x.budget, errors="coerce").notna()]
        x = x[x.feasible > 0]
        if len(x) == 0:
            continue
        ax.errorbar(x.budget.astype(float), x.test_rmse_mean, yerr=x.test_rmse_sd, marker="o", ms=2.5,
                    lw=1.0, capsize=1.5, color=COL[m], label=LAB[m])
    for kind in ["fullap_ldp", "mitopk_ldp"]:
        x = bb[(bb.problem == problem) & (bb.method == kind)]
        lab = LAB[kind] if kind == "fullap_ldp" else mi_label
        ax.errorbar(x.budget, x.test_rmse_mean, yerr=x.test_rmse_sd, marker="s", ms=2.3, lw=1.0, ls="--",
                    capsize=1.5, color=COL[kind], label=lab)
    ax.axhline(npv["nonprivate"], color="black", lw=0.8, ls=":")
    ax.text(1.02, npv["nonprivate"], "non-private", fontsize=6, va="bottom", transform=ax.get_yaxis_transform())
    ax.axhline(refs["centroid_rmse"], color="gray", lw=0.8, ls="-.")
    ax.text(1.02, refs["centroid_rmse"], "data-free centroid", fontsize=6, va="center",
            transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set_xlabel("Total per-query privacy budget $\\epsilon_{\\mathrm{total}}$")
    ax.set_ylabel("Held-out 3D RMSE (m)")
    ax.set_title(budgets_lbl, fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.30), ncol=2, columnspacing=0.8,
              handlelength=1.8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/{out}.pdf")
    fig.savefig(f"{FIG}/{out}.png", dpi=220)
    plt.close(fig)


def main():
    seeds_main = [1, 2, 3, 4, 5]
    seeds_sod = {"SOD-CETC331": [1, 2, 3, 4, 5], "SOD-HCXY": [1, 2, 3], "SOD-SYL": [1, 2, 3]}
    report = {}

    # ---- Pareto quality (validation fronts, union normalization)
    pq = []
    conv_all = {}
    for pn in ["UJIIndoorLoc", "SOD-CETC331", "SOD-HCXY", "SOD-SYL"]:
        methods = MAIN + ABL if pn == "UJIIndoorLoc" else MAIN
        smap = {m: (seeds_main if pn in ("UJIIndoorLoc", "SOD-CETC331") else [1, 2, 3]) for m in methods}
        if pn == "UJIIndoorLoc":
            smap = {m: seeds_main for m in MAIN}
            smap["CR-HNSGA-II (no repair)"] = [1, 2, 3]
        df, conv = pareto_quality(pn, RB, methods, smap)
        pq.append(df)
        conv_all[pn] = conv
    PQ = pd.concat(pq, ignore_index=True)
    PQ.to_csv(f"{RB}/analysis/pareto_quality.csv", index=False)
    print(PQ.round(4).to_string(index=False))

    # ---- Welch tests at fixed budgets
    wt = []
    wt.append(welch_table("UJIIndoorLoc", RB, [40, 160, 640, 2560],
                          MAIN + ["CR-HNSGA-II (no repair)"],
                          {m: seeds_main for m in MAIN} | {"CR-HNSGA-II (no repair)": [1, 2, 3]}))
    for pn in ["SOD-CETC331", "SOD-HCXY", "SOD-SYL"]:
        wt.append(welch_table(pn, RB, [40, 160, 640], MAIN, {m: seeds_sod[pn] for m in MAIN}))
    WT = pd.concat(wt, ignore_index=True)
    WT.to_csv(f"{RB}/analysis/welch_tests.csv", index=False)
    print(WT.round(4).to_string(index=False))

    # ---- Theory checks
    t2 = mc_theorem2()
    t2.to_csv(f"{RB}/analysis/theorem2_mc.csv", index=False)
    print(t2.round(4).to_string(index=False))
    cc = corollary_check()
    cc.to_csv(f"{RB}/analysis/corollary_ratio.csv", index=False)
    print(cc.to_string(index=False))
    tp = top1_preservation()
    tp.to_csv(f"{RB}/analysis/top1_preservation.csv", index=False)
    print(tp.round(4).to_string(index=False))

    # ---- export convergence curves for the notebook
    rowsc = []
    for pn, conv in conv_all.items():
        for m, c in conv.items():
            for g in range(c.shape[0]):
                rowsc.append(dict(problem=pn, method=m, generation=g + 1, HV_mean=c[g, 0], HV_sd=c[g, 1]))
    pd.DataFrame(rowsc).to_csv(f"{RB}/analysis/hv_convergence.csv", index=False)

    # ---- Convergence figure (UJI and SOD-SYL)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.4))
    for ax, pn in zip(axes, ["UJIIndoorLoc", "SOD-SYL"]):
        for m, c in conv_all[pn].items():
            g = np.arange(1, len(c) + 1)
            ax.plot(g, c[:, 0], color=COL[m], lw=1.0, label=LAB[m])
            ax.fill_between(g, c[:, 0] - c[:, 1], c[:, 0] + c[:, 1], color=COL[m], alpha=0.12, lw=0)
        ax.set_xlabel("Generation")
        ax.set_ylabel("Hypervolume (union-normalized)")
        ax.set_title(pn, fontsize=8)
        ax.grid(alpha=0.25, lw=0.4)
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_hv_convergence.pdf")
    fig.savefig(f"{FIG}/fig_hv_convergence.png", dpi=220)
    plt.close(fig)

    # ---- Privacy-utility figures
    refs = json.load(open(f"{RB}/data_free_references.json"))
    npdf = pd.read_csv(f"{RB}/summary_nonprivate.csv")
    npv = {pn: float(npdf[(npdf.problem == pn) & (npdf.kind == "nonprivate_full")].rmse.iloc[0]) for pn in refs}
    fig_privacy_utility("UJIIndoorLoc", "UJIIndoorLoc (M = 520)", "fig_pu_uji", refs["UJIIndoorLoc"],
                        {"nonprivate": npv["UJIIndoorLoc"]}, mi_label="MI-Top-52 uniform LDP")
    for pn, lbl, M in [("SOD-CETC331", "SODIndoorLoc CETC331 (M = 52)", 52),
                       ("SOD-HCXY", "SODIndoorLoc HCXY (M = 56)", 56), ("SOD-SYL", "SODIndoorLoc SYL (M = 46)", 46)]:
        K = int(round(0.10 * M))
        fig_privacy_utility(pn, lbl, f"fig_pu_{pn.split('-')[1]}", refs[pn], {"nonprivate": npv[pn]},
                            mi_label=f"MI-Top-{K} uniform LDP")

    # ---- Validation vs test (optimism) and Pareto fronts (seed 1, UJI)
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    scat = []
    for m in ["CR-HNSGA-II", "Unrepaired NSGA-II", "CR-HMOEA/D"]:
        st = crh.load_state("UJIIndoorLoc", m, 1, f"{RB}/ckpt")
        S, Ev, Fv = crh.final_front(st)
        for r in Fv:
            scat.append(dict(method=m, f1_val=r[0], f2=r[1], f3=r[2]))
        ax.scatter(Fv[:, 1], Fv[:, 0], s=6, color=COL[m], alpha=0.8, label=LAB[m] + " (validation)")
    ax.set_xscale("log")
    ax.set_xlabel("Privacy loss $f_2 = \\sum_j s_j\\epsilon_j$")
    ax.set_ylabel("Validation 3D RMSE (m)")
    ax.set_title("Validation Pareto fronts, UJI, seed 1", fontsize=8)
    pd.DataFrame(scat).to_csv(f"{RB}/analysis/pareto_front_uji_seed1.csv", index=False)
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_pareto_uji.pdf")
    fig.savefig(f"{FIG}/fig_pareto_uji.png", dpi=220)
    plt.close(fig)

    # ---- Config A vs B sensitivity (UJI, CR-HNSGA-II)
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for R, lab, ls in [(RA, "Config A (tighter bounds)", "--"), (RB, "Config B (wider bounds)", "-")]:
        b = pd.read_csv(f"{R}/summary_budget_matched.csv")
        x = b[(b.problem == "UJIIndoorLoc") & (b.method == "CR-HNSGA-II")]
        x = x[pd.to_numeric(x.budget, errors="coerce").notna() & (x.feasible > 0)]
        ax.errorbar(x.budget.astype(float), x.test_rmse_mean, yerr=x.test_rmse_sd, marker="o", ms=2.5,
                    lw=1.0, ls=ls, capsize=1.5, label=lab, color=COL["CR-HNSGA-II"])
    ax.axhline(refs["UJIIndoorLoc"]["centroid_rmse"], color="gray", lw=0.8, ls="-.")
    ax.set_xscale("log")
    ax.set_xlabel("Total per-query privacy budget $\\epsilon_{\\mathrm{total}}$")
    ax.set_ylabel("Held-out 3D RMSE (m)")
    ax.set_title("Search-space sensitivity (CR-HNSGA-II, UJI)", fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_config_sensitivity.pdf")
    fig.savefig(f"{FIG}/fig_config_sensitivity.png", dpi=220)
    plt.close(fig)

    # ---- Scaling figure: top-1 preservation vs E/sqrt(K)
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for K in sorted(tp.K.unique()):
        x = tp[tp.K == K]
        ax.errorbar(x.snr_proxy, x.top1_preserved, yerr=x.top1_sd, marker="o", ms=2.5, lw=0.9, capsize=1.5,
                    label=f"K = {K}")
    ax.set_xscale("log")
    ax.set_xlabel("$\\epsilon_{\\mathrm{total}}/\\sqrt{K}$")
    ax.set_ylabel("Top-1 neighbour preserved (fraction)")
    ax.set_title("Ranking-relevant signal-to-noise scaling (UJI)", fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_scaling_top1.pdf")
    fig.savefig(f"{FIG}/fig_scaling_top1.png", dpi=220)
    plt.close(fig)
    print("analysis complete")


if __name__ == "__main__":
    main()
