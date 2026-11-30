"""
run_tenx.py — cnmfgpu on a 10x Genomics public dataset (Xenium or Visium), against 10x's own graph-based clusters.

    python benchmarks/run_tenx.py <folder with the matrix .h5 and analysis.tar.gz> <name> [min_counts] [k list, e.g. 4,6,8,10,13,15]

Cells (or spots) with fewer than min_counts counts (default 20 for Xenium panels under 1,000 genes, 50 otherwise) are left out of
the fit; nothing is removed from the files. Panels under 1,000 genes: all genes, k 6-20. Larger: cNMF's 2,000 over-dispersed
genes (the whole panel for Xenium 5K), k 10-30. k = largest k with stability >= 0.8. Reference: 10x's graph-based clusters
(analysis/clustering/gene_expression_graphclust) and their top differential genes.

For each cluster: the program that separates it best (AUROC of usage). For each program: the cluster it separates best, and in
how many clusters it has a mean usage >= 0.10. A program with no cluster at AUROC >= 0.75 is one that clustering does not show
as a group. Outputs: results/tenx/<name>/ (k_selection.csv, programs.csv, clusters.csv, summary.json).
"""
import glob
import io
import json
import os
import sys
import tarfile
import time

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_lib as C  # noqa: E402
import cnmfgpu as cg  # noqa: E402


def from_tar(tar, suffix):
    if os.path.isdir(tar):                                      # an unpacked analysis folder (Visium HD binned outputs)
        m = glob.glob(os.path.join(tar, "**", "*" + suffix), recursive=True)
        return pd.read_csv(m[0]) if m else None
    with tarfile.open(tar) as t:
        m = [x for x in t.getmembers() if x.name.endswith(suffix)]
        return pd.read_csv(io.BytesIO(t.extractfile(m[0]).read())) if m else None


def main(folder, name, min_counts=None, klist=None):
    out = os.path.join(C.HERE, "results", "tenx", name)
    os.makedirs(out, exist_ok=True)
    h5 = glob.glob(os.path.join(folder, "*filtered_feature_bc_matrix.h5")) or glob.glob(os.path.join(folder, "*matrix.h5"))
    a = sc.read_10x_h5(h5[0])                                   # Visium (HD) folders also hold a raw matrix: use the filtered one
    a.var_names_make_unique()
    small = a.n_vars < 1000
    min_counts = int(min_counts) if min_counts else (20 if small else 50)
    tar = (glob.glob(os.path.join(folder, "*analysis.tar.gz")) + glob.glob(os.path.join(folder, "analysis")))[0]
    cl = from_tar(tar, "graphclust/clusters.csv").set_index("Barcode").Cluster          # .../gene_expression_graphclust/ or .../graphclust/
    de = from_tar(tar, "graphclust/differential_expression.csv")
    tot = np.asarray(a.X.sum(1)).ravel()
    keep = (tot >= min_counts) & a.obs_names.isin(cl.index)
    m = a[keep].copy()
    sc.pp.filter_genes(m, min_cells=10)
    print(name, "| all", a.shape, "| fitted", m.shape, "| left out: low counts", int((tot < min_counts).sum()), "| unclustered",
          int((~a.obs_names.isin(cl.index)).sum()), flush=True)
    ks = [int(x) for x in klist.split(",")] if klist else ([6, 8, 10, 12, 14, 16, 18, 20] if small else [10, 15, 20, 25, 30])
    genes = list(m.var_names) if (small or m.n_vars < 6000) else None
    c = cg.ConsensusNMF(os.path.join(C.HERE, "runs", "tenx"), name)
    sj = os.path.join(out, "summary.json")
    minutes = json.load(open(sj)).get("minutes_factorisation") if os.path.exists(sj) else None
    if not c.meta.get("factorize"):
        t = time.time()
        c.run(m, ks=ks, n_restarts=30, device="auto", seed=14, genes=genes)
        minutes = round((time.time() - t) / 60, 1)
    K = c.k_selection()
    K.to_csv(os.path.join(out, "k_selection.csv"), index=False)
    k = C.choose_k(K)
    prog = c.saved_consensus(k) or c.consensus(k)
    U = prog.usage.copy(); U.columns = [f"P{p}" for p in U.columns]
    Z = prog.spectra_z.copy(); Z.index = [f"P{p}" for p in Z.index]
    lab = cl.reindex(U.index).astype(int).values
    ids = sorted(set(lab))
    auc = pd.DataFrame({p: {g: roc_auc_score((lab == g).astype(int), U[p].values) for g in ids} for p in U.columns})
    mean = U.groupby(lab).mean()
    depth = np.log(np.asarray(m[U.index].X.sum(1)).ravel())
    PG = pd.DataFrame({"top_genes": [", ".join(Z.loc[p].sort_values(ascending=False).index[:12]) for p in Z.index],
                       "mean_usage": U.mean().round(4).values, "cells_usage>=0.25": (U >= 0.25).sum().values,
                       "best_cluster": auc.idxmax(0).values, "best_cluster_auroc": auc.max(0).round(3).values,
                       "clusters_with_mean_usage>=0.10": (mean >= 0.10).sum(0).values,
                       "r_log_counts": [round(float(np.corrcoef(U[p].values, depth)[0, 1]), 2) for p in U.columns]}, index=Z.index)
    PG.index.name = "program"
    PG.to_csv(os.path.join(out, "programs.csv"))
    fc = [x for x in de.columns if "Log2 fold change" in x]
    top = {}
    for col in fc:
        g = int(col.split()[1])
        top[g] = ", ".join(de.sort_values(col, ascending=False)["Feature Name"].head(8))
    CL = pd.DataFrame({"cells": pd.Series(lab).value_counts().reindex(ids).values, "top_genes_10x": [top.get(g, "") for g in ids],
                       "best_program": auc.idxmax(1).values, "best_program_auroc": auc.max(1).round(3).values,
                       "best_program_genes": [", ".join(Z.loc[p].sort_values(ascending=False).index[:6]) for p in auc.idxmax(1).values]}, index=ids)
    CL.index.name = "cluster"
    CL.to_csv(os.path.join(out, "clusters.csv"))
    dom = U.idxmax(1).values
    S = {"cells": int(a.n_obs), "cells_fitted": int(m.n_obs), "cells_low_counts": int((tot < min_counts).sum()),
         "k_rule": "stability >= 0.8" if (K.stability >= 0.8).any() else "no k reached 0.8: most stable k", "genes": int(m.n_vars), "min_counts": min_counts, "clusters_10x": len(ids), "k": int(k),
         "k_grid": ks, "minutes_factorisation": minutes, "clusters_auroc>=0.9": int((auc.max(1) >= 0.9).sum()),
         "clusters_auroc_0.75-0.9": int(((auc.max(1) >= 0.75) & (auc.max(1) < 0.9)).sum()), "clusters_auroc<0.75": int((auc.max(1) < 0.75).sum()),
         "programs_without_a_cluster_auroc<0.75": int((auc.max(0) < 0.75).sum()),
         "ARI_dominant_program_vs_10x_clusters": round(float(adjusted_rand_score(lab, dom)), 2),
         "NMI_dominant_program_vs_10x_clusters": round(float(normalized_mutual_info_score(lab, dom)), 2)}
    json.dump(S, open(sj, "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 95)
    print(K.round(3).to_string(index=False)); print(json.dumps(S))
    print(PG.to_string()); print(CL.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
