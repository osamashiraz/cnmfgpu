"""
dilly_cnv_check.py — are single-tumour programs of Dilly et al. 2024 (GSE269313) copy-number segments?

    python benchmarks/dilly_cnv_check.py blocks       env cnmfgpu. cg.gene_blocks on the 132 per-tumour programs
                                                      -> results/dilly/malignant/gene_blocks.csv
    python benchmarks/dilly_cnv_check.py infercnv     an env with infercnvpy and without pyarrow (pip install infercnvpy scanpy).
                                                      inferCNV on all nuclei, non-malignant cells as reference, then the chr5
                                                      Cdk6 / Abcb1 region -> results/dilly/malignant/chr5_infercnv.csv

Gene positions: benchmarks/data/download_gene_positions.sh. Both steps use expression only.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "dilly", "malignant")
POS = os.path.join(HERE, "data", "mouse_gene_positions.tsv")
H5 = os.path.join(HERE, "data", "dilly", "dilly_kpc_snrnaseq.h5ad")
AUTO = [str(i) for i in range(1, 20)] + ["X"]


def blocks():
    import cnmfgpu as cg
    pos = cg.read_gene_positions(POS)
    pos = pos[pos.chromosome.isin(AUTO)]
    tp = json.load(open(os.path.join(OUT, "tumour_programs.json")))
    T = cg.gene_blocks(tp, pos)
    T.insert(0, "sample", [p.rsplit("_P", 1)[0] for p in T.index])
    T.sort_values("n_block", ascending=False).to_csv(os.path.join(OUT, "gene_blocks.csv"))
    print(T[T.block].sort_values("n_block", ascending=False).drop(columns="block_genes").to_string())


def infercnv():
    import anndata as ad
    import infercnvpy as cnv
    import scanpy as sc
    sys.path.insert(0, HERE)
    from dilly_chr5_region import REGION
    raw = ad.read_h5ad(H5)
    pos = pd.read_csv(POS, sep="\t").dropna(subset=["gene"]).drop_duplicates("gene").set_index("gene")
    pos = pos[pos.chromosome.astype(str).isin(AUTO)]
    a = raw[:, raw.var_names.isin(pos.index)].copy()
    a.var["chromosome"] = "chr" + pos.loc[a.var_names, "chromosome"].astype(str).values
    a.var["start"] = pos.loc[a.var_names, "start"].values
    a.var["end"] = pos.loc[a.var_names, "end"].values
    sc.pp.filter_genes(a, min_cells=int(0.01 * a.n_obs))
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    cnv.tl.infercnv(a, reference_key="cell_type", reference_cat=[c for c in a.obs.cell_type.unique() if c != "malignant"],
                    window_size=50, step=5, n_jobs=6, chunksize=3000)
    X = np.asarray(a.obsm["X_cnv"].todense(), dtype=np.float32)
    cp = dict(a.uns["cnv"]["chr_pos"])
    order = sorted(cp, key=cp.get)
    end5 = cp[order[order.index("chr5") + 1]]
    g5 = a.var[a.var.chromosome == "chr5"].sort_values("start")
    first = g5.start.values[np.arange(0, len(g5), 5)[: end5 - cp["chr5"]]] / 1e6          # first gene of every chr5 window
    c5 = cp["chr5"] + np.flatnonzero(first <= 8.0)
    other = np.setdiff1d(np.arange(X.shape[1]), np.arange(cp["chr5"], end5))
    mal = (a.obs.cell_type == "malignant").values
    smp = a.obs["sample"].astype(str).values
    tot = np.asarray(raw.X.sum(1)).ravel()
    r = np.asarray(raw[:, REGION].X.sum(1)).ravel() / tot
    high = (r / np.median(r[mal]) > 3) & mal                                             # the expression flag of dilly_chr5_region.py
    s5 = X[:, c5].mean(1)
    S = sorted(set(smp[mal]))
    half = np.random.default_rng(0).random(len(smp)) < 0.5
    M = np.vstack([X[mal & (smp == s) & ~high & half][:, other].mean(0) for s in S])
    M = M - M.mean(0)
    glob = X[mal][:, other].mean(0)

    def own(k, s):          # share of nuclei whose genome-wide profile (chr5 left out) is closest to their own tumour's
        Z = X[k][:, other] - glob
        cc = np.corrcoef(np.vstack([Z, M]))[: Z.shape[0], Z.shape[0]:]
        return round(100 * float((np.array(S)[cc.argmax(1)] == s).mean()), 0)

    rows = []
    for s in S:
        m = mal & (smp == s)
        f, u = m & high, m & ~high
        row = {"sample": s, "group": a.obs.loc[m, "group"].iloc[0], "flagged_nuclei": int(f.sum()), "infercnv_chr5_unflagged": round(float(s5[u].mean()), 3),
               "own_tumour_pct_unflagged": own(u & ~half, s)}
        if f.sum() >= 20:
            row.update({"infercnv_chr5_flagged": round(float(s5[f].mean()), 3),
                        "pct_unflagged_above_flagged_median": round(100 * float((s5[u] > np.median(s5[f])).mean()), 1), "own_tumour_pct_flagged": own(f, s)})
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "chr5_infercnv.csv"), index=False)
    print("reference cells, chr5 value: mean", round(float(s5[~mal].mean()), 3), "sd", round(float(s5[~mal].std()), 3))
    print(T.to_string(index=False))


if __name__ == "__main__":
    {"blocks": blocks, "infercnv": infercnv}[sys.argv[1]]()
