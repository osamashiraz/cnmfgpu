"""
run_speed_tissue.py — the speed and agreement test on a tissue section: the s1 crop of examples/03_tissue_section.ipynb
(Xenium 5K mouse pancreas, cells with >= 50 transcripts, all 4,711 panel genes), k = 16, 30 restarts.

  gpu            cnmfgpu batched PyTorch engine on the GPU
  sklearn_N      original cNMF (scikit-learn), N worker processes
Timing is the factorize step only, as in run_speed.py. Agreement: consensus programs of the two engines at the same k, matched by
Pearson r of the gene scores (cg.match).

    python benchmarks/run_speed_tissue.py [workers] [s1_crop | mouse_brain] [k]     (env cnmfgpu; defaults 8, s1_crop, 16)
    -> results/speed_<tissue | mouse_brain>.csv, results/agreement_<...>_k<k>.csv   (mouse_brain: the public 10x section of example 4)
"""
import os
import platform
import sys

import anndata as ad
import numpy as np
import pandas as pd

import cnmfgpu as cg

HERE = os.path.dirname(os.path.abspath(__file__))
K = 16

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    data = sys.argv[2] if len(sys.argv) > 2 else "s1_crop"
    K = int(sys.argv[3]) if len(sys.argv) > 3 else K
    if data == "s1_crop":
        a = ad.read_h5ad(os.path.join(HERE, "..", "examples", "data", "s1_crop.h5ad"))
        a = a[~a.obs.low_counts].copy()
    else:                                                    # public 10x mouse brain (examples/data/download_mouse_brain.sh)
        import scanpy as sc
        a = sc.read_10x_h5(os.path.join(HERE, "..", "examples", "data", "mouse_brain", "cell_feature_matrix.h5"), gex_only=False)
        a = a[:, a.var.feature_types == "Gene Expression"].copy()
        a = a[np.asarray(a.X.sum(1)).ravel() >= 50].copy()
    tag = "tissue" if data == "s1_crop" else data
    rows, prog = [], {}
    for label, dev, w in (("gpu", "auto", 1), (f"sklearn_{workers}", "sklearn", workers)):
        c = cg.ConsensusNMF(os.path.join(HERE, "runs", "speed_" + tag), label)
        c.prepare(a, [K], n_restarts=30, seed=14, genes=list(a.var_names))
        c.factorize(device=dev, workers=w)
        rows.append({"dataset": data, "cells": c.meta["cells"], "genes": c.meta["genes"], "k": K, "restarts": 30, "engine": label,
                     "device": c.meta["factorize"]["device"], "processes": w, "minutes": c.meta["factorize"]["minutes"]})
        print(rows[-1], flush=True)
        c.combine()
        prog[label] = c.consensus(K)
    T = pd.DataFrame(rows)
    T["machine"] = platform.processor() + " / " + platform.machine() + f", {os.cpu_count()} cores"
    T.to_csv(os.path.join(HERE, "results", f"speed_{tag}.csv"), index=False)
    g, s = prog["gpu"], prog[f"sklearn_{workers}"]
    m = cg.match(g.spectra_z, s.spectra_z)
    m["gpu_program"] = m.a.map(g.names())
    m["cnmf_program"] = m.b.map(s.names())
    u = pd.concat([g.usage[m.a].set_axis(range(len(m)), axis=1), s.usage.loc[g.usage.index, m.b].set_axis(range(len(m)), axis=1)], axis=1, keys=["g", "s"])
    m["usage_r"] = [u["g"][i].corr(u["s"][i]) for i in range(len(m))]
    m.to_csv(os.path.join(HERE, "results", f"agreement_{tag}_k{K}.csv"), index=False)
    print(T.to_string(index=False))
    print(m.round(4).to_string(index=False))
