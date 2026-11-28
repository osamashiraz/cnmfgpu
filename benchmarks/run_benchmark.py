"""
run_benchmark.py — does cnmfgpu retrieve known biology on public datasets?

Datasets (downloaded by scanpy into benchmarks/data):
  pbmc3k  — 10x PBMC 3k (Seurat / scanpy tutorial), raw counts; labels = the scanpy tutorial's annotated clusters (pbmc3k_processed
            'louvain': CD4 T, CD14 monocytes, B, CD8 T, NK, FCGR3A monocytes, dendritic, megakaryocytes) for its 2,638 cells;
  paul15  — mouse myeloid progenitors (Paul et al. 2015, scanpy trajectory tutorial), counts; labels = 'paul15_clusters' collapsed to
            lineage (Ery, MEP, Mk, GMP, DC, Baso, Mo, Neu, Eos, Lymph);
  visium_lymph_node — 10x Visium human lymph node (scanpy spatial tutorial), in-tissue spots; no labels (spots are mixtures).
Steps (rules fixed before looking): genes in >= 3 cells; cNMF over K_GRID with the GPU engine (30 restarts, tol 1e-6, cNMF's 2,000
over-dispersed genes); k = the largest k with stability >= 0.8, else the most stable k; consensus at every k (density threshold:
histogram rule).
Checks at the chosen k (and, for label recovery, at every k):
  - gene sets: top-50 Z genes of each program vs PanglaoDB cell types and MSigDB Hallmark (hypergeometric, background = genes in the
    data, BH per library; mouse symbols upper-cased);
  - labels: per label, the program whose usage best separates its cells from the rest (AUROC) — label recovered when AUROC >= 0.9;
    ARI / NMI of each cell's dominant program vs the labels;
  - engines: the same run with cNMF's original scikit-learn engine (CPU) — programs matched (mutual best, Z spectra r) and time;
  - stability: 5 random halves of the cells, each half fitted at k (GPU) — share of programs found again (mutual best, r >= 0.7);
  - space (Visium): Moran's I of each program's usage over the 6 nearest spots.
Outputs: benchmarks/results/<dataset>/ tables (k_selection.csv, programs.csv, labels_by_k.csv, label_auc.csv, engines.csv,
split_halves.csv, summary.json) and figures (k_selection.png, usage_by_label.png, spatial.png).

    python benchmarks/run_benchmark.py pbmc3k|paul15|visium_lymph_node      (env cnmfgpu)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import hypergeom
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score

import cnmfgpu as cg

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
sc.settings.datasetdir = DATA
K_GRID = {"pbmc3k": [4, 5, 6, 7, 8, 9, 10, 12, 14], "paul15": [5, 6, 7, 8, 9, 10, 12, 14, 16],
          "visium_lymph_node": [5, 6, 7, 8, 9, 10, 12, 14, 16]}
N_RESTARTS, N_TOP, SEED = 30, 50, 14
GS = json.load(open(os.path.join(DATA, "genesets.json")))


def load(name):
    if name == "pbmc3k":
        raw, proc = sc.datasets.pbmc3k(), sc.datasets.pbmc3k_processed()
        a = raw[proc.obs_names].copy()
        a.obs["label"] = proc.obs.louvain.astype(str).values
    elif name == "paul15":
        a = sc.datasets.paul15()
        a.obs["label"] = a.obs.paul15_clusters.astype(str).str.replace(r"^\d+", "", regex=True).values
    else:
        a = sc.datasets.visium_sge("V1_Human_Lymph_Node")
        a = a[a.obs.in_tissue.astype(int) == 1].copy()
    a.var_names_make_unique()
    sc.pp.filter_genes(a, min_cells=3)
    return a


def enrich(top, universe, lib):
    U = set(universe)
    rows = []
    for term, genes in GS[lib].items():
        g = set(genes) & U
        if len(g) < 5:
            continue
        hit = len(set(top) & g)
        p = hypergeom.sf(hit - 1, len(U), len(g), len(top)) if hit else 1.0
        rows.append((term, hit, p))
    d = pd.DataFrame(rows, columns=["term", "overlap", "p"]).sort_values("p")
    d["padj"] = np.minimum(1, d.p * len(d) / np.arange(1, len(d) + 1))
    d["padj"] = d.padj[::-1].cummin()[::-1]
    return d


def label_metrics(usage, labels):
    dom = usage.idxmax(axis=1)
    out = {"ARI": adjusted_rand_score(labels, dom), "NMI": normalized_mutual_info_score(labels, dom)}
    auc = []
    for l in sorted(labels.unique()):
        y = (labels == l).to_numpy()
        if y.sum() < 10:
            continue
        a = {p: roc_auc_score(y, usage[p]) for p in usage.columns}
        best = max(a, key=a.get)
        auc.append({"label": l, "cells": int(y.sum()), "best_program": best, "auroc": round(a[best], 4),
                    "mean_usage_in_label": round(float(usage.loc[y, best].mean()), 3), "mean_usage_elsewhere": round(float(usage.loc[~y, best].mean()), 3)})
    A = pd.DataFrame(auc)
    out["labels_recovered"] = int((A.auroc >= 0.9).sum()) if len(A) else 0
    out["labels"] = len(A)
    return out, A


def morans_i(values, coords, k=6):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    idx = nn.kneighbors(coords, return_distance=False)[:, 1:]
    z = values - values.mean()
    num = (z[:, None] * z[idx]).sum() / (len(z) * k)
    return float(num / (z ** 2).mean())


def main(name):
    out = os.path.join(HERE, "results", name)
    runs = os.path.join(HERE, "runs", name)
    os.makedirs(out, exist_ok=True)
    a = load(name)
    upper = name == "paul15"
    summ = {"dataset": name, "cells": int(a.n_obs), "genes": int(a.n_vars)}
    print(f"[{name}] {a.n_obs} cells x {a.n_vars} genes", flush=True)

    c = cg.ConsensusNMF(runs, "gpu")
    t0 = time.time()
    ks = c.run(a, ks=K_GRID[name], n_restarts=N_RESTARTS, device="auto", seed=SEED)
    summ["gpu_minutes_all_k"] = round((time.time() - t0) / 60, 2)
    ks.to_csv(os.path.join(out, "k_selection.csv"), index=False)
    ok = ks[ks.stability >= 0.8]
    k = int(ok.k.max()) if len(ok) else int(ks.loc[ks.stability.idxmax(), "k"])
    summ["k_chosen"], summ["k_rule"] = k, "largest k with stability >= 0.8, else most stable"
    progs = {int(kk): c.consensus(int(kk)) for kk in ks.k}
    prog = progs[k]

    # gene sets
    universe = [g.upper() if upper else g for g in a.var_names]
    rows = []
    for p in prog.spectra_z.index:
        top = prog.spectra_z.loc[p].sort_values(ascending=False).index[:N_TOP]
        topu = [g.upper() if upper else g for g in top]
        r = {"program": p, "top_genes": ", ".join(top[:10]), "mean_usage": round(float(prog.usage[p].mean()), 4)}
        for lib, short in (("PanglaoDB_Augmented_2021", "celltype"), ("MSigDB_Hallmark_2020", "hallmark")):
            e = enrich(topu, universe, lib)
            r[f"best_{short}"] = e.term.iloc[0] if len(e) and e.padj.iloc[0] < 0.05 else ""
            r[f"best_{short}_padj"] = float(e.padj.iloc[0]) if len(e) else np.nan
            r[f"best_{short}_overlap"] = int(e.overlap.iloc[0]) if len(e) else 0
        rows.append(r)
    PG = pd.DataFrame(rows)
    summ["programs_with_celltype_term"] = int((PG.best_celltype != "").sum())
    summ["programs_with_hallmark_term"] = int((PG.best_hallmark != "").sum())

    # labels
    if "label" in a.obs:
        lab = a.obs.label.loc[prog.usage.index]
        lk = []
        for kk, pr in progs.items():
            m, _ = label_metrics(pr.usage, lab)
            lk.append({"k": kk, **{x: m[x] for x in ("ARI", "NMI", "labels_recovered", "labels")}})
        pd.DataFrame(lk).round(4).to_csv(os.path.join(out, "labels_by_k.csv"), index=False)
        m, A = label_metrics(prog.usage, lab)
        A.to_csv(os.path.join(out, "label_auc.csv"), index=False)
        summ.update({f"labels_{x}": (round(m[x], 3) if isinstance(m[x], float) else m[x]) for x in m})
        M = prog.usage.groupby(lab.values).mean()
        names = prog.names()
        fig, ax = plt.subplots(figsize=(0.55 * k + 3, 0.4 * len(M) + 1.6))
        im = ax.imshow(M, cmap="Greys", aspect="auto", vmin=0)
        ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index, fontsize=9)
        ax.set_xticks(range(k)); ax.set_xticklabels([names[p] for p in M.columns], rotation=90, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.03, label="mean usage")
        ax.set_title(f"{name}: mean program usage per published label (k = {k})", fontsize=10, loc="left")
        fig.tight_layout(); fig.savefig(os.path.join(out, "usage_by_label.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

    # engines
    e = cg.ConsensusNMF(runs, "sklearn")
    t0 = time.time()
    e.run(a, ks=[k], n_restarts=N_RESTARTS, device="sklearn", seed=SEED, workers=1)
    t_sk = (time.time() - t0) / 60
    ps = e.consensus(k, density_threshold=prog.density_threshold)
    g1 = cg.ConsensusNMF(runs, "gpu_k")
    t0 = time.time()
    g1.run(a, ks=[k], n_restarts=N_RESTARTS, device="auto", seed=SEED)
    t_g = (time.time() - t0) / 60
    mm = cg.match(ps.spectra_z, prog.spectra_z)
    ur = [np.corrcoef(ps.usage[i], prog.usage.loc[ps.usage.index, j])[0, 1] for i, j in zip(mm.a, mm.b)]
    EN = pd.DataFrame([{"k": k, "sklearn_minutes": round(t_sk, 2), "gpu_minutes": round(t_g, 2), "speedup": round(t_sk / t_g, 1),
                        "sklearn_factorize_min": e.meta["factorize"]["minutes"], "gpu_factorize_min": g1.meta["factorize"]["minutes"],
                        "programs_mutual": int(mm.mutual.sum()), "spectra_r_min": round(mm.r.min(), 4), "usage_r_min": round(float(np.min(ur)), 4)}])
    EN.to_csv(os.path.join(out, "engines.csv"), index=False)
    summ.update({f"engines_{x}": EN.iloc[0][x] for x in EN.columns if x != "k"})

    # split halves of cells
    rng = np.random.default_rng(SEED)
    sh = []
    for s in range(5):
        perm = rng.permutation(a.n_obs)
        Z = {}
        for h, idx in (("h0", perm[: a.n_obs // 2]), ("h1", perm[a.n_obs // 2:])):
            hc = cg.ConsensusNMF(runs, f"split{s}_{h}")
            hc.run(a[np.sort(idx)].copy(), ks=[k], n_restarts=N_RESTARTS, device="auto", seed=SEED + s)
            Z[h] = hc.consensus(k).spectra_z
        C0, C1, C01 = cg.corr_rows(prog.spectra_z, Z["h0"]), cg.corr_rows(prog.spectra_z, Z["h1"]), cg.corr_rows(Z["h0"], Z["h1"])
        for p in prog.spectra_z.index:
            x, y = C0.loc[p].idxmax(), C1.loc[p].idxmax()
            mutual = C01.loc[x].idxmax() == y and C01[y].idxmax() == x
            sh.append({"split": s, "program": p, "r": float(C01.loc[x, y]), "found": bool(mutual and C01.loc[x, y] >= 0.7)})
    SH = pd.DataFrame(sh)
    SH.to_csv(os.path.join(out, "split_halves.csv"), index=False)
    rep = SH.groupby("program").found.mean()
    PG["split_half_found"] = PG.program.map(rep)
    summ["programs_found_in_all_halves"] = int((rep == 1).sum())
    summ["programs_found_in_ge80pct_halves"] = int((rep >= 0.8).sum())

    # space
    if "spatial" in a.obsm:
        xy = pd.DataFrame(a.obsm["spatial"], index=a.obs_names).loc[prog.usage.index].to_numpy()
        PG["morans_i"] = [round(morans_i(prog.usage[p].to_numpy(), xy), 3) for p in PG.program]
        summ["morans_i_median"] = float(PG.morans_i.median())
        show = PG.sort_values("mean_usage", ascending=False).program[:8].tolist()
        names = prog.names()
        fig, axs = plt.subplots(2, 4, figsize=(16, 8))
        for ax, p in zip(axs.ravel(), show):
            ax.scatter(xy[:, 0], xy[:, 1], c=prog.usage[p], s=6, cmap="magma", vmin=0, vmax=np.percentile(prog.usage[p], 99))
            ax.set_title(f"{names[p]}\n{PG.set_index('program').loc[p, 'best_celltype'] or ''}", fontsize=9)
            ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(out, "spatial.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
    PG.to_csv(os.path.join(out, "programs.csv"), index=False)

    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(ks.k, ks.stability, "o-", color="#0072B2"); ax.axhline(0.8, ls="--", color="grey"); ax.axvline(k, color="#D55E00", lw=0.8)
    ax.set_xlabel("k"); ax.set_ylabel("stability"); ax.set_title(f"{name}: chosen k = {k}", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "k_selection.png"), dpi=200); plt.close(fig)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float), flush=True)
    print(PG.drop(columns=[c_ for c_ in PG.columns if c_.endswith("_overlap")]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
