"""
run_araujo.py — tumour-cell programs in KRAS G12C lung tumours treated with RAS inhibitors (Araujo et al. 2024, GSE270541).

One cell line (KL2) grown as tumours in mice; vehicle and five drug arms for 7 days (4 tumours each), drug release (3) and
rechallenge (7). The paper did not use NMF. Here: cnmfgpu on the cells the authors labelled tumour cells (TME == "TumorCells"),
k grid 6-20, k = largest k with stability >= 0.8; mean usage per tumour; each arm against vehicle with tumours as replicates
(t-test on logit usage, BH across programs within an arm; tumours with < 200 tumour cells left out of the tests).

    python benchmarks/run_araujo.py <araujo_counts_all_cells.h5ad>      (env cnmfgpu)

The h5ad is the raw counts and cell metadata exported from the deposited Seurat object (RNA counts layer; obs: Treatment,
DetailedID, TME, ...). Outputs: results/araujo/ (k_selection.csv, programs.csv, per_tumour_usage.csv, treatment_tests.csv,
gene_blocks.csv, usage_by_paper_cluster.csv, summary.json).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import ttest_ind

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_lib as C  # noqa: E402
import cnmfgpu as cg  # noqa: E402
from run_dilly_malignant import bh, logit  # noqa: E402

OUT = os.path.join(C.HERE, "results", "araujo")
RUNS = os.path.join(C.HERE, "runs", "araujo")
POS = os.path.join(C.HERE, "data", "mouse_gene_positions.tsv")
MARK = {"mucinous": ["Muc5ac", "Muc6", "Tff1", "Tff2", "Gkn1", "Gkn2", "Agr2", "Muc2", "Spdef", "Ltf"],
        "alveolar": ["Sftpc", "Sftpb", "Sftpa1", "Lamp3", "Nkx2-1", "Ager", "Hopx"], "cycling": ["Mki67", "Top2a"],
        "MAPK targets": ["Dusp6", "Spry2", "Spry4", "Etv4", "Etv5", "Fosl1", "Phlda1"], "interferon": ["Isg15", "Ifit1", "Ifit3", "Irf7"],
        "MHC": ["H2-Ab1", "H2-Aa", "Cd74", "H2-K1", "B2m"], "EMT": ["Vim", "Zeb1", "Zeb2", "Fn1", "Twist1"]}
REF, MIN_CELLS = "Vehicle_D7", 200


def main(h5):
    os.makedirs(OUT, exist_ok=True)
    a = sc.read_h5ad(h5)
    m = a[a.obs.TME == "TumorCells"].copy()
    sc.pp.filter_genes(m, min_cells=10)
    n = m.obs.groupby("DetailedID").size()
    print("tumour cells", m.shape, "| tumours", len(n), "| with >=", MIN_CELLS, "cells:", int((n >= MIN_CELLS).sum()), flush=True)
    c = cg.ConsensusNMF(RUNS, "tumour_cells")
    sj = os.path.join(OUT, "summary.json")
    minutes = json.load(open(sj)).get("minutes_factorisation_8_k_30_restarts") if os.path.exists(sj) else None
    if not c.meta.get("factorize"):
        t = time.time()
        c.run(m, ks=[6, 8, 10, 12, 14, 16, 18, 20], n_restarts=30, device="auto", seed=14)
        minutes = round((time.time() - t) / 60, 1)
    ks = c.k_selection()
    ks.to_csv(os.path.join(OUT, "k_selection.csv"), index=False)
    k = C.choose_k(ks)
    prog = c.saved_consensus(k) or c.consensus(k)
    U = prog.usage.copy(); U.columns = [f"P{p}" for p in U.columns]
    Z = prog.spectra_z.copy(); Z.index = [f"P{p}" for p in Z.index]
    top = {p: list(Z.loc[p].sort_values(ascending=False).index[:100]) for p in Z.index}
    obs = m.obs.loc[U.index]
    T = U.groupby(obs["DetailedID"].values).mean()
    T.insert(0, "tumour_cells", n.reindex(T.index).values)
    T.insert(0, "group", obs.groupby("DetailedID").Treatment.first().reindex(T.index).values)
    T.round(4).to_csv(os.path.join(OUT, "per_tumour_usage.csv"))
    share = U.groupby(obs["DetailedID"].values).sum() / U.sum()
    depth = np.log(obs.nCount_RNA.values)
    rows = []
    for p in Z.index:
        h = C.enrich(top[p][:50], list(m.var_names), "MSigDB_Hallmark_2020", upper=True)
        r = {"program": p, "top_genes": ", ".join(top[p][:14]), "mean_usage": round(float(U[p].mean()), 4),
             "hallmark": "; ".join(h[h.padj < 0.05].term.head(3)), "top_tumour": share[p].idxmax(), "top_tumour_share": round(float(share[p].max()), 3),
             "r_log_counts": round(float(np.corrcoef(U[p].values, depth)[0, 1]), 2)}
        for gname, gl in MARK.items():
            r[gname] = ", ".join(f"{g}({top[p].index(g) + 1})" for g in gl if g in top[p])
        rows.append(r)
    PG = pd.DataFrame(rows)
    ok = T[T.tumour_cells >= MIN_CELLS]
    tests = []
    for g in [x for x in ok.group.unique() if x != REF]:
        part = []
        for p in Z.index:
            va, vb = ok.loc[ok.group == g, p].to_numpy(), ok.loc[ok.group == REF, p].to_numpy()
            if len(va) < 3:
                continue
            part.append({"program": p, "arm": g, "n_arm": len(va), "n_vehicle": len(vb), "mean_arm": va.mean(), "mean_vehicle": vb.mean(),
                         "log2_ratio": float(np.log2((va.mean() + 1e-4) / (vb.mean() + 1e-4))), "p": float(ttest_ind(logit(va), logit(vb)).pvalue),
                         "all_arm_above_all_vehicle": bool(va.min() > vb.max()), "all_arm_below_all_vehicle": bool(va.max() < vb.min())})
        if part:
            d = pd.DataFrame(part); d["q"] = bh(d.p); tests.append(d)
    TT = pd.concat(tests)
    TT.round(5).to_csv(os.path.join(OUT, "treatment_tests.csv"), index=False)
    PG["arms_q<0.05"] = [", ".join(f"{r.arm}({r.log2_ratio:+.1f})" for r in TT[(TT.program == p) & (TT.q < 0.05)].itertuples()) for p in PG.program]
    PG.to_csv(os.path.join(OUT, "programs.csv"), index=False)
    # against the paper's own tumour-cell clusters (TC1-8, obs ClusterFine): the paper clustered, it did not use NMF
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score
    cl = obs.ClusterFine.astype(str).values
    BY = U.groupby(cl).mean()
    BY.insert(0, "median_counts", obs.groupby(cl).nCount_RNA.median().reindex(BY.index).values)
    BY.insert(0, "cells", pd.Series(cl).value_counts().reindex(BY.index).values)
    auc = pd.DataFrame({p: {k_: roc_auc_score((cl == k_).astype(int), U[p].values) for k_ in BY.index} for p in U.columns})
    BY["best_program"] = auc.idxmax(1)
    BY["best_auroc"] = auc.max(1).round(3)
    BY.round(4).to_csv(os.path.join(OUT, "usage_by_paper_cluster.csv"))
    dom = U.idxmax(1).values
    agree = {"ARI_dominant_program_vs_paper_clusters": round(float(adjusted_rand_score(cl, dom)), 2),
             "NMI_dominant_program_vs_paper_clusters": round(float(normalized_mutual_info_score(cl, dom)), 2),
             "clusters_auroc>=0.9": int((auc.max(1) >= 0.9).sum()), "clusters_auroc_0.75-0.9": int(((auc.max(1) >= 0.75) & (auc.max(1) < 0.9)).sum()),
             "clusters_auroc<0.75": int((auc.max(1) < 0.75).sum())}
    if os.path.exists(POS):
        pos = cg.read_gene_positions(POS)
        pos = pos[pos.chromosome.isin([str(i) for i in range(1, 20)] + ["X"])]
        cg.gene_blocks(Z, pos).to_csv(os.path.join(OUT, "gene_blocks.csv"))
    json.dump({"tumour_cells": int(m.n_obs), "genes": int(m.n_vars), "tumours": int(len(n)), "tumours_tested": int(len(ok)), "k": int(k),
               "minutes_factorisation_8_k_30_restarts": minutes, "tests_q<0.05": int((TT.q < 0.05).sum()), "tests": int(len(TT)), **agree},
              open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 110); pd.set_option("display.max_columns", 30)
    print(ks.to_string(index=False)); print("k =", k, "| minutes", minutes)
    print(PG.drop(columns=["hallmark"]).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
