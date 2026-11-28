"""
compare_lib.py — standard single-cell pipeline vs cnmfgpu programs, on public datasets.

Standard pipeline (scanpy / Seurat tutorials): normalise to 10,000 counts per cell, log1p, 2,000 highly variable genes (Seurat
flavour), scale (max 10), PCA, kNN graph (15 neighbours, 40 PCs), Leiden clustering, UMAP, Wilcoxon marker genes.
Comparison of programs (cnmfgpu, usage per cell) with the published / standard labels:
  - per label: the program whose usage best separates the label's cells from the rest (AUROC); recovered >= 0.9, partial 0.75–0.9,
    missed < 0.75;
  - per program: its best label (AUROC) and class —
      'cell type'  the program is the best program of a label it separates (AUROC >= 0.9),
      'sub-state'  it separates a label (AUROC >= 0.75) whose best program is another one (it splits that label),
      'shared'     used across labels (no label with AUROC >= 0.75): candidate activity / cross-cutting program;
  - gene agreement: overlap of each matched program's top-50 genes with the label's top-50 Wilcoxon markers (hypergeometric p);
  - structure inside labels: programs with mean usage >= 0.1 in the label;
  - ARI / NMI of Leiden clusters and of each cell's dominant program against the labels.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import hypergeom
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
sc.settings.datasetdir = DATA
GS = json.load(open(os.path.join(DATA, "genesets.json")))
N_TOP = 50


# ---- datasets --------------------------------------------------------------------------------------------------------------------
def load(name):
    """RAW counts AnnData; obs['label'] = published / author labels where they exist; obs['batch'] where relevant."""
    if name == "pbmc3k":
        raw, proc = sc.datasets.pbmc3k(), sc.datasets.pbmc3k_processed()
        a = raw[proc.obs_names].copy()
        a.obs["label"] = proc.obs.louvain.astype(str).values
    elif name == "paul15":
        a = sc.datasets.paul15()
        a.obs["label"] = a.obs.paul15_clusters.astype(str).str.replace(r"^\d+", "", regex=True).values
    elif name == "visium_lymph_node":
        a = sc.datasets.visium_sge("V1_Human_Lymph_Node")
        a = a[a.obs.in_tissue.astype(int) == 1].copy()
    elif name in ("baron_human", "baron_mouse"):
        import glob
        sp_ = "human" if name == "baron_human" else "mouse"
        parts = []
        for f in sorted(glob.glob(os.path.join(DATA, "baron", f"*_{sp_}*_umifm_counts.csv.gz"))):
            d = pd.read_csv(f, index_col=0)
            meta, X = d.iloc[:, :2], d.iloc[:, 2:]
            ad_ = sc.AnnData(X=sp.csr_matrix(X.to_numpy(np.float32)), obs=meta.copy(), var=pd.DataFrame(index=X.columns))
            ad_.obs["batch"] = os.path.basename(f).split("_")[1]
            ad_.obs_names = ad_.obs.batch + "_" + ad_.obs_names.astype(str)
            parts.append(ad_)
        a = sc.concat(parts)
        a.obs["label"] = a.obs.assigned_cluster.astype(str).values
    elif name == "byrnes":
        import glob
        parts = []
        for m in sorted(glob.glob(os.path.join(DATA, "byrnes", "*.mtx.gz"))):
            pre = m[: -len(".mtx.gz")]
            X = sc.read_mtx(m).X
            genes = pd.read_csv(pre + "_genes.tsv.gz", sep="\t", header=None)
            bc = pd.read_csv(pre + "_barcodes.tsv.gz", sep="\t", header=None)[0].astype(str)
            if X.shape[0] == len(genes):
                X = X.T
            ad_ = sc.AnnData(X=sp.csr_matrix(X, dtype=np.float32), var=pd.DataFrame(index=genes[1].astype(str).values))
            s = os.path.basename(pre).split("_", 1)[1]
            ad_.obs_names = (s + "_" + bc).values
            ad_.obs["batch"], ad_.obs["stage"] = s, s.split("_")[0]
            ad_.var_names_make_unique()
            parts.append(ad_)
        a = sc.concat(parts, join="inner")
        a.var_names_make_unique()
        mt = a.var_names.str.startswith("mt-")
        tot = np.asarray(a.X.sum(axis=1)).ravel()
        a.obs["pct_mt"] = np.asarray(a[:, mt].X.sum(axis=1)).ravel() / np.maximum(tot, 1) * 100
        a.obs["n_genes"] = np.asarray((a.X > 0).sum(axis=1)).ravel()
        a = a[(a.obs.n_genes >= 500) & (a.obs.pct_mt < 10)].copy()
    elif name == "dilly":
        a = sc.read_h5ad(os.path.join(DATA, "dilly", "dilly_kpc_snrnaseq.h5ad"))
    else:
        raise ValueError(name)
    a.var_names_make_unique()
    sc.pp.filter_genes(a, min_cells=3)
    return a


# ---- standard pipeline ------------------------------------------------------------------------------------------------------------
def standard_pipeline(a, resolution=1.0, n_hvg=2000, n_pcs=40, seed=0, batch_key=None):
    """Tutorial pipeline; returns log-normalised AnnData (all genes; raw counts in layers['counts']) with leiden, UMAP, PCA."""
    b = a.copy()
    b.layers["counts"] = b.X.copy()
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    sc.pp.highly_variable_genes(b, n_top_genes=n_hvg, flavor="seurat", batch_key=batch_key)
    c = b[:, b.var.highly_variable].copy()
    sc.pp.scale(c, max_value=10)
    sc.tl.pca(c, n_comps=50, random_state=seed)
    sc.pp.neighbors(c, n_neighbors=15, n_pcs=n_pcs, random_state=seed, transformer="sklearn")   # exact kNN (pynndescent output trips umap here)
    sc.tl.leiden(c, resolution=resolution, random_state=seed, flavor="igraph", n_iterations=2, directed=False)
    sc.tl.umap(c, random_state=seed)
    b.obs["leiden"] = c.obs.leiden.values
    b.obsm["X_pca"], b.obsm["X_umap"] = c.obsm["X_pca"], c.obsm["X_umap"]
    return b


def markers(b, groupby, n=N_TOP):
    """Top n Wilcoxon marker genes per group (log-normalised data, group vs rest)."""
    sc.tl.rank_genes_groups(b, groupby, method="wilcoxon", n_genes=n, use_raw=False)
    r = b.uns["rank_genes_groups"]["names"]
    return {g: list(r[g]) for g in r.dtype.names}


def annotate_by_markers(b, marker_sets, cluster_key="leiden"):
    """Cluster -> name of the marker set with the highest mean score (scanpy score_genes) in that cluster; ties / no genes -> 'unassigned'."""
    S = {}
    for nm, genes in marker_sets.items():
        g = [x for x in genes if x in b.var_names]
        if len(g) < 1:
            continue
        sc.tl.score_genes(b, g, score_name="_s", random_state=0, ctrl_size=max(50, len(g)))
        S[nm] = b.obs["_s"].to_numpy()
    S = pd.DataFrame(S, index=b.obs_names)
    M = S.groupby(b.obs[cluster_key].values).mean()
    Z = (M - M.mean()) / M.std().replace(0, 1)
    return {cl: (Z.loc[cl].idxmax() if Z.loc[cl].max() > 0.5 else "unassigned") for cl in M.index}, M


# ---- comparison -----------------------------------------------------------------------------------------------------------------
def enrich(top, universe, lib, upper=False):
    U = {g.upper() if upper else g for g in universe}
    top = [g.upper() if upper else g for g in top]
    rows = []
    for term, genes in GS[lib].items():
        gs = set(genes) & U
        if len(gs) < 5:
            continue
        hit = len(set(top) & gs)
        rows.append((term, hit, hypergeom.sf(hit - 1, len(U), len(gs), len(top)) if hit else 1.0))
    d = pd.DataFrame(rows, columns=["term", "overlap", "p"]).sort_values("p")
    d["padj"] = np.minimum(1, d.p * len(d) / np.arange(1, len(d) + 1))[::-1].cummin()[::-1] if len(d) else []
    return d


def compare(usage, spectra_z, labels, label_markers, universe, leiden=None, upper=False):
    """usage: cells x programs (rows sum to 1); spectra_z: programs x genes; labels: Series (same cells); label_markers: label -> genes."""
    labels = labels.loc[usage.index].astype(str)
    progs = list(usage.columns)
    labs = [l for l in sorted(labels.unique()) if (labels == l).sum() >= 10]
    AUC = pd.DataFrame({l: {p: roc_auc_score((labels == l).to_numpy(), usage[p]) for p in progs} for l in labs})   # programs x labels
    MEAN = usage.groupby(labels.values).mean().loc[labs]                                                       # labels x programs
    top = {p: list(spectra_z.loc[p].sort_values(ascending=False).index[:N_TOP]) for p in progs}
    lab_rows = []
    for l in labs:
        p = AUC[l].idxmax()
        a = float(AUC.loc[p, l])
        mk = [g for g in label_markers.get(l, [])][:N_TOP]
        ov = sorted(set(top[p]) & set(mk))
        U = len(universe)
        pv = hypergeom.sf(len(ov) - 1, U, len(mk), N_TOP) if ov else 1.0
        inside = [q for q in progs if MEAN.loc[l, q] >= 0.1]
        lab_rows.append({"label": l, "cells": int((labels == l).sum()), "best_program": p, "auroc": round(a, 4),
                         "status": "recovered" if a >= 0.9 else ("partial" if a >= 0.75 else "missed"),
                         "marker_overlap": len(ov), "marker_overlap_p": pv, "shared_markers": ", ".join(ov[:12]),
                         "programs_used_inside": ", ".join(f"{q} ({MEAN.loc[l, q]:.2f})" for q in sorted(inside, key=lambda q: -MEAN.loc[l, q]))})
    L = pd.DataFrame(lab_rows)
    best_of_label = dict(zip(L.label, L.best_program))
    prog_rows = []
    for p in progs:
        bl = AUC.loc[p].idxmax()
        a = float(AUC.loc[p, bl])
        if a >= 0.9 and best_of_label.get(bl) == p:
            cls = "cell type"
        elif a >= 0.75 and best_of_label.get(bl) != p:
            cls = "sub-state"
        elif a >= 0.75:
            cls = "cell type"
        else:
            cls = "shared"
        h = enrich(top[p], universe, "MSigDB_Hallmark_2020", upper)
        c = enrich(top[p], universe, "PanglaoDB_Augmented_2021", upper)
        prog_rows.append({"program": p, "top_genes": ", ".join(top[p][:10]), "mean_usage": round(float(usage[p].mean()), 4),
                          "best_label": bl, "auroc": round(a, 4), "class": cls,
                          "labels_using_it": ", ".join(f"{l} ({MEAN.loc[l, p]:.2f})" for l in MEAN.index[MEAN[p] >= 0.1]),
                          "hallmark": h.term.iloc[0] if len(h) and h.padj.iloc[0] < 0.05 else "",
                          "hallmark_padj": float(h.padj.iloc[0]) if len(h) else np.nan,
                          "panglao": c.term.iloc[0] if len(c) and c.padj.iloc[0] < 0.05 else ""})
    P = pd.DataFrame(prog_rows)
    dom = usage.idxmax(axis=1)
    summ = {"labels": len(labs), "recovered": int((L.status == "recovered").sum()), "partial": int((L.status == "partial").sum()),
            "missed": int((L.status == "missed").sum()), "programs": len(progs),
            "programs_cell_type": int((P["class"] == "cell type").sum()), "programs_sub_state": int((P["class"] == "sub-state").sum()),
            "programs_shared": int((P["class"] == "shared").sum()),
            "ARI_dominant_program": round(adjusted_rand_score(labels, dom), 3), "NMI_dominant_program": round(normalized_mutual_info_score(labels, dom), 3)}
    if leiden is not None:
        lv = leiden.loc[usage.index].astype(str)
        summ.update({"ARI_leiden": round(adjusted_rand_score(labels, lv), 3), "NMI_leiden": round(normalized_mutual_info_score(labels, lv), 3),
                     "leiden_clusters": int(lv.nunique())})
    return {"labels": L, "programs": P, "auc": AUC, "mean_usage": MEAN, "summary": summ}


def choose_k(ks):
    ok = ks[ks.stability >= 0.8]
    return int(ok.k.max()) if len(ok) else int(ks.loc[ks.stability.idxmax(), "k"])
