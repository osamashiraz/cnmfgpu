"""
run_compare.py — standard pipeline vs cnmfgpu on one dataset; saves what the comparison notebooks show.

Labels: published / author labels where deposited (pbmc3k: scanpy tutorial; paul15: Paul et al. 2015; baron_*: Baron et al. 2016;
dilly: the authors' annotation in the Seurat objects); otherwise (visium_lymph_node, byrnes) the standard pipeline's Leiden clusters
annotated with literature marker sets (MARKER_SETS; cluster -> best-scoring set).
cnmfgpu: GPU, 30 restarts, cNMF's 2,000 over-dispersed genes, k grid per dataset, k = largest k with stability >= 0.8 (else the most
stable); runs of run_benchmark.py are reused when present.
Outputs (results/<dataset>/compare/): cells.parquet (labels, leiden, UMAP, usage per program), label_markers.json, labels.csv,
programs.csv, auc.csv, mean_usage.csv, summary.json, k_selection.csv.

    python benchmarks/run_compare.py <dataset>      (env cnmfgpu)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_lib as C  # noqa: E402
import cnmfgpu as cg  # noqa: E402

K_GRID = {"pbmc3k": [4, 5, 6, 7, 8, 9, 10, 12, 14], "paul15": [5, 6, 7, 8, 9, 10, 12, 14, 16],
          "visium_lymph_node": [5, 6, 7, 8, 9, 10, 12, 14, 16], "baron_human": [8, 10, 12, 14, 16, 18, 20, 22],
          "baron_mouse": [6, 8, 10, 12, 14, 16], "byrnes": [8, 10, 12, 14, 16, 18, 20, 24, 28, 32], "dilly": [8, 10, 12, 14, 16, 18, 20, 24]}
RES = {"pbmc3k": 1.0, "paul15": 1.0, "visium_lymph_node": 1.0, "baron_human": 1.0, "baron_mouse": 1.0, "byrnes": 1.0, "dilly": 0.8}
MARKER_SETS = {
    "visium_lymph_node": {
        "B follicle": ["MS4A1", "CD19", "CD22", "FCER2", "CR2", "BANK1"], "Germinal centre": ["RGS13", "AICDA", "BCL6", "MKI67", "TOP2A", "STMN1"],
        "T zone": ["CD3E", "CCR7", "IL7R", "CCL19", "CCL21", "LAMP3"], "Plasma cells": ["JCHAIN", "MZB1", "XBP1", "IGHG1", "IGKC", "IGHA1"],
        "Medulla / macrophages": ["CD68", "C1QB", "MARCO", "CD209", "LYVE1", "SIGLEC1"], "FDC": ["FDCSP", "CR2", "CLU", "VCAM1", "CXCL13"],
        "HEV / endothelium": ["ACKR1", "PLVAP", "VWF", "MADCAM1", "PECAM1"], "Fibroblasts / capsule": ["COL1A1", "COL3A1", "DCN", "LUM", "SFRP2"],
        "Smooth muscle": ["ACTA2", "MYH11", "TAGLN", "DES"]},
    "byrnes": {
        "Acinar": ["Cpa1", "Ptf1a", "Cel", "Rbpjl", "Ctrb1", "Cpb1"], "Ductal / trunk": ["Sox9", "Hnf1b", "Spp1", "Krt19", "Anxa2"],
        "Endocrine progenitor (Neurog3)": ["Neurog3", "Neurod2", "Hes6", "Btbd17", "Gadd45a"], "Fev-high endocrine progenitor": ["Fev", "Pcsk1n", "Cck", "Gch1", "Vwa5b2"],
        "Beta": ["Ins1", "Ins2", "Iapp", "Mafa", "Nkx6-1"], "Alpha": ["Gcg", "Arx", "Irx2", "Ttr"], "Delta": ["Sst", "Hhex", "Rbp4"],
        "Epsilon": ["Ghrl", "Mboat4"], "Mesenchyme": ["Col1a1", "Col3a1", "Pdgfra", "Dcn", "Twist1"], "Mesothelium": ["Msln", "Upk3b", "Wt1", "Lrrn4"],
        "Endothelium": ["Pecam1", "Cdh5", "Kdr", "Plvap"], "Immune": ["Ptprc", "Fcer1g", "C1qa", "Lyz2"], "Neural crest / Schwann": ["Sox10", "Plp1", "Mpz"],
        "Pericyte / smooth muscle": ["Rgs5", "Acta2", "Pdgfrb", "Myh11"], "Erythroid": ["Hba-a1", "Hbb-y", "Hba-x", "Alas2"]}}


def main(name):
    out = os.path.join(C.HERE, "results", name, "compare")
    runs = os.path.join(C.HERE, "runs", name)
    os.makedirs(out, exist_ok=True)
    a = C.load(name)
    upper = name in ("paul15", "byrnes", "baron_mouse", "dilly")
    print(f"[{name}] {a.n_obs} cells x {a.n_vars} genes", flush=True)
    t0 = time.time()
    b = C.standard_pipeline(a, resolution=RES[name])
    t_std = (time.time() - t0) / 60
    if "label" not in b.obs or b.obs["label"].isna().all():
        ann, M = C.annotate_by_markers(b, MARKER_SETS[name])
        b.obs["label"] = b.obs.leiden.map(ann).astype(str).values
        M.round(4).to_csv(os.path.join(out, "cluster_marker_scores.csv"))
        json.dump(ann, open(os.path.join(out, "cluster_annotation.json"), "w"), indent=1)
        label_source = "standard pipeline: Leiden clusters annotated with literature marker sets"
    else:
        label_source = "published / author labels"
    lm = C.markers(b, "label")
    json.dump(lm, open(os.path.join(out, "label_markers.json"), "w"))
    lm_leiden = C.markers(b, "leiden")
    json.dump(lm_leiden, open(os.path.join(out, "leiden_markers.json"), "w"))

    c = cg.ConsensusNMF(runs, "gpu")
    t0 = time.time()
    if c.meta.get("factorize") and sorted(c.meta.get("ks", [])) == sorted(K_GRID[name]):
        ks = c.k_selection()
        t_nmf = c.meta["factorize"]["minutes"]
    else:
        ks = c.run(a, ks=K_GRID[name], n_restarts=30, device="auto", seed=14)
        t_nmf = (time.time() - t0) / 60
    ks.to_csv(os.path.join(out, "k_selection.csv"), index=False)
    k = C.choose_k(ks)
    prog = c.saved_consensus(k) or c.consensus(k)
    usage = prog.usage.copy()
    usage.columns = [f"P{p}" for p in usage.columns]
    spz = prog.spectra_z.copy()
    spz.index = [f"P{p}" for p in spz.index]
    R = C.compare(usage, spz, b.obs["label"], lm, list(a.var_names), leiden=b.obs["leiden"], upper=upper)
    cells = pd.DataFrame({"label": b.obs.label.astype(str), "leiden": b.obs.leiden.astype(str),
                          "umap1": b.obsm["X_umap"][:, 0], "umap2": b.obsm["X_umap"][:, 1]}, index=b.obs_names)
    for col in ("batch", "stage", "group", "sample"):
        if col in b.obs:
            cells[col] = b.obs[col].astype(str)
    if "spatial" in a.obsm:
        cells["x"], cells["y"] = a.obsm["spatial"][:, 0], a.obsm["spatial"][:, 1]
    cells = cells.join(usage)
    cells.to_parquet(os.path.join(out, "cells.parquet"))
    spz.T.sort_values(by=spz.index[0], ascending=False).head(0)
    {p: list(spz.loc[p].sort_values(ascending=False).index[:100]) for p in spz.index}
    json.dump({p: list(spz.loc[p].sort_values(ascending=False).index[:100]) for p in spz.index}, open(os.path.join(out, "program_top_genes.json"), "w"))
    for key in ("labels", "programs"):
        R[key].to_csv(os.path.join(out, f"{key}.csv"), index=False)
    R["auc"].round(4).to_csv(os.path.join(out, "auc.csv"))
    R["mean_usage"].round(4).to_csv(os.path.join(out, "mean_usage.csv"))
    summ = {"dataset": name, "cells": int(a.n_obs), "genes": int(a.n_vars), "label_source": label_source, "k": k,
            "standard_minutes": round(t_std, 2), "cnmfgpu_minutes_k_scan": round(t_nmf, 2), **R["summary"]}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float), flush=True)
    pd.set_option("display.width", 250)
    print(R["labels"].drop(columns=["marker_overlap_p"]).to_string(index=False), flush=True)
    print(R["programs"].drop(columns=["hallmark_padj"]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
