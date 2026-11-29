"""
shines_tables.py — tables behind docs/img/shines.png ("where NMF shines"), from fits already made by the other scripts.

    python benchmarks/shines_tables.py <folder of the 10x colon cancer Xenium dataset (spatial/)>      (env cnmfgpu)
    -> results/shines/paul15_erythroid.csv, paul15_umap.csv, colon_program_by_cluster.csv, colon_small_programs.csv,
       colon_zoom.csv (cells of one 1.2 mm window: position, 10x cluster, usage of the stem-like and enteroendocrine programs),
       dilly_pooled_share.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_lib as C  # noqa: E402
import cnmfgpu as cg  # noqa: E402
from run_tenx import from_tar  # noqa: E402

OUT = os.path.join(C.HERE, "results", "shines")


def main(colon):
    os.makedirs(OUT, exist_ok=True)
    # 1. gradient: erythroid cells of paul15 along the three erythroid programs
    c = pd.read_parquet(os.path.join(C.HERE, "results", "paul15", "compare", "cells.parquet"))
    e = c[c.label.isin(["MEP", "Ery"])].copy()
    e["order"] = (e.P4 - e.P5).rank(pct=True)                 # Gata2/Apoe (P5) -> Car1 (P1) -> Hba (P4)
    e[["label", "leiden", "order", "P5", "P1", "P4"]].sort_values("order").to_csv(os.path.join(OUT, "paul15_erythroid.csv"))
    c[["label", "leiden", "umap1", "umap2", "P5", "P1", "P4"]].round(4).to_csv(os.path.join(OUT, "paul15_umap.csv"))
    # 2-3. colon cancer Xenium: programs against 10x clusters
    run = cg.ConsensusNMF(os.path.join(C.HERE, "runs", "tenx"), "xenium_colon_cancer")
    prog = run.saved_consensus(20)
    U = prog.usage.copy(); U.columns = [f"P{p}" for p in U.columns]
    cl = from_tar(glob.glob(os.path.join(colon, "*analysis.tar.gz"))[0], "graphclust/clusters.csv").set_index("Barcode").Cluster
    lab = cl.reindex(U.index).astype(int)
    U.groupby(lab.values).mean().round(4).to_csv(os.path.join(OUT, "colon_program_by_cluster.csv"))
    Z = prog.spectra_z.copy(); Z.index = [f"P{p}" for p in Z.index]
    rows = []
    for p in U.columns:
        hi = U[p] >= 0.25
        comp = lab[hi].value_counts(normalize=True)
        rows.append({"program": p, "top_genes": ", ".join(Z.loc[p].sort_values(ascending=False).index[:5]), "cells_high": int(hi.sum()),
                     "clusters_holding_80pct": int((comp.cumsum() < 0.8).sum() + 1) if hi.any() else 0,
                     "largest_cluster_share": round(float(comp.iloc[0]), 3) if hi.any() else np.nan,
                     "clusters_mean_usage>=0.10": int((U[p].groupby(lab.values).mean() >= 0.10).sum())})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "colon_small_programs.csv"), index=False)
    # one 1.2 mm window with many stem-like cells and many clusters
    cells = pd.read_parquet(glob.glob(os.path.join(colon, "*cells.parquet"))[0]).set_index("cell_id")
    xy = cells.reindex(U.index)[["x_centroid", "y_centroid"]]
    W = 1200.0
    gx, gy = (xy.x_centroid // (W / 2)).astype(int), (xy.y_centroid // (W / 2)).astype(int)
    best, score = None, -1
    for i in range(gx.max()):
        for j in range(gy.max()):
            m = gx.between(i, i + 1) & gy.between(j, j + 1)
            if m.sum() < 5000:
                continue
            s = (U.loc[m, "P3"] >= 0.25).sum() * lab[m].nunique() * (U.loc[m, "P20"] >= 0.25).sum() ** 0.5
            if s > score:
                best, score = (i, j), s
    i, j = best
    m = gx.between(i, i + 1) & gy.between(j, j + 1)
    Zm = pd.DataFrame({"x": xy.x_centroid[m] - xy.x_centroid[m].min(), "y": xy.y_centroid[m] - xy.y_centroid[m].min(), "cluster": lab[m],
                       "stem_like_P3": U.loc[m, "P3"], "enteroendocrine_P20": U.loc[m, "P20"]}).round(3)
    Zm.to_csv(os.path.join(OUT, "colon_zoom.csv"))
    # 4. Dilly pooled fit: share of each program's usage from its top tumour
    P = pd.read_csv(os.path.join(C.HERE, "results", "dilly", "malignant", "programs.csv"))
    P[["program", "top_genes", "top_tumour", "top_tumour_share"]].to_csv(os.path.join(OUT, "dilly_pooled_share.csv"), index=False)
    print("written to", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
