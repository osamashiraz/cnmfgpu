"""
run_dilly_malignant.py — malignant-cell programs in KPC tumours treated with MRTX1133 (Dilly et al. 2024, GSE269313).

1. Pooled: cnmfgpu on all malignant nuclei (authors' cell_type == 'malignant'), GPU, 30 restarts, cNMF's 2,000 over-dispersed genes,
   k grid 6-20, k = largest k with stability >= 0.8 (else most stable).
2. Authors' style: cnmfgpu per tumour (k 4-9, k by the same rule within the tumour), each program summarised by its top-50 genes;
   programs of all tumours clustered by 1 - Jaccard (average linkage, cut 0.8 = Jaccard 0.2); clusters with programs from >= 3 tumours =
   metaprograms (MP genes = the 50 genes most often in its programs' lists). (The paper used sklearn NMF per sample, k 4-9, 100 runs,
   robust programs, Jaccard clustering; this reproduces the design, not their exact lists, which are in their Table S8.)
3. Pooled programs vs metaprograms: best Jaccard of top-50 genes.
4. Paper's genes in each pooled program's top-100 (classical Tff1 Tff2 Muc5ac Spdef Creb3l1; mesenchymal Zeb1 Snai1 Vim; pEMT Ybx1 Sox4
   Jun Junb Jund; cycling Mki67 Top2a; amplified Myc Yap1 Cdk6 Abcb1a Abcb1b Kras); Hallmark enrichment.
5. Treatment: per tumour mean usage (tumour = replicate); Early MRTX1133 vs Early Vehicle (3 v 3) and MRTX1133-resistant vs Vehicle
   (6 v 5): pooled t-test of logit usage, BH across programs within each comparison; plus the top tumour's share of each program (a
   program carried by one tumour, e.g. an amplicon, is tumour-specific).
Outputs: results/dilly/malignant/ (programs.csv, metaprograms.csv, program_vs_metaprogram.csv, per_tumour_usage.csv, treatment_tests.csv,
cells.parquet with UMAP of the malignant nuclei, summary.json, k_selection.csv, tumour_programs.json).

    python benchmarks/run_dilly_malignant.py      (env cnmfgpu)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import ttest_ind

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_lib as C  # noqa: E402
import cnmfgpu as cg  # noqa: E402

OUT = os.path.join(C.HERE, "results", "dilly", "malignant")
RUNS = os.path.join(C.HERE, "runs", "dilly_malignant")
GENES = {"classical": ["Tff1", "Tff2", "Muc5ac", "Spdef", "Creb3l1"], "mesenchymal": ["Zeb1", "Snai1", "Vim"],
         "pEMT": ["Ybx1", "Sox4", "Jun", "Junb", "Jund"], "cycling": ["Mki67", "Top2a"],
         "amplified": ["Myc", "Yap1", "Cdk6", "Abcb1a", "Abcb1b", "Kras"]}
COMPS = [("Early MRTX1133", "Early Vehicle"), ("MRTX1133 resistant", "Vehicle")]


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    r = p[o] * len(p) / np.arange(1, len(p) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty(len(p)); q[o] = np.minimum(r, 1)
    return q


def logit(v, eps=1e-4):
    v = np.clip(v, eps, 1 - eps)
    return np.log(v / (1 - v))


def main():
    os.makedirs(OUT, exist_ok=True)
    a = C.load("dilly")
    m = a[a.obs.label == "malignant"].copy()
    sc.pp.filter_genes(m, min_cells=10)
    print("malignant nuclei", m.shape, m.obs.group.value_counts().to_dict(), flush=True)
    # pooled
    c = cg.ConsensusNMF(RUNS, "pooled")
    if not c.meta.get("factorize"):
        c.run(m, ks=[6, 8, 10, 12, 14, 16, 18, 20], n_restarts=30, device="auto", seed=14)
    ks = c.k_selection()
    ks.to_csv(os.path.join(OUT, "k_selection.csv"), index=False)
    k = C.choose_k(ks)
    prog = c.saved_consensus(k) or c.consensus(k)
    U = prog.usage.copy(); U.columns = [f"P{p}" for p in U.columns]
    Z = prog.spectra_z.copy(); Z.index = [f"P{p}" for p in Z.index]
    top = {p: list(Z.loc[p].sort_values(ascending=False).index[:100]) for p in Z.index}
    rows = []
    for p in Z.index:
        h = C.enrich(top[p][:50], list(m.var_names), "MSigDB_Hallmark_2020", upper=True)
        r = {"program": p, "top_genes": ", ".join(top[p][:12]), "mean_usage": round(float(U[p].mean()), 4),
             "hallmark": "; ".join(h[h.padj < 0.05].term.head(3)), "hallmark_padj": float(h.padj.iloc[0]) if len(h) else np.nan}
        for gname, gl in GENES.items():
            r[f"{gname}_genes_in_top100"] = ", ".join(f"{g}({top[p].index(g) + 1})" for g in gl if g in top[p])
        rows.append(r)
    PG = pd.DataFrame(rows)
    # per tumour usage and tests
    obs = m.obs.loc[U.index]
    T = U.groupby(obs["sample"].values).mean()
    grp = obs.groupby("sample").group.first()
    T.insert(0, "group", grp.reindex(T.index).values)
    T.round(4).to_csv(os.path.join(OUT, "per_tumour_usage.csv"))
    share = (U.groupby(obs["sample"].values).sum() / U.sum())
    PG["top_tumour"] = share.idxmax().reindex(PG.program).values
    PG["top_tumour_share"] = share.max().reindex(PG.program).round(3).values
    tests = []
    for a_, b_ in COMPS:
        part = []
        for p in Z.index:
            va, vb = T.loc[T.group == a_, p].to_numpy(), T.loc[T.group == b_, p].to_numpy()
            part.append({"program": p, "test": a_, "reference": b_, "mean_test": va.mean(), "mean_ref": vb.mean(),
                         "log2_ratio": float(np.log2((va.mean() + 1e-4) / (vb.mean() + 1e-4))),
                         "p": float(ttest_ind(logit(va), logit(vb)).pvalue)})
        d = pd.DataFrame(part); d["q"] = bh(d.p); d["hit"] = d.q < 0.1
        tests.append(d)
    TT = pd.concat(tests)
    TT.round(5).to_csv(os.path.join(OUT, "treatment_tests.csv"), index=False)
    for a_, _ in COMPS:
        d = TT[TT.test == a_].set_index("program")
        PG[f"{a_} vs ref (log2, q)"] = [f"{d.loc[p, 'log2_ratio']:+.2f} ({d.loc[p, 'q']:.3f})" for p in PG.program]
    # authors' style: per tumour, then metaprograms
    tprog = {}
    for s in sorted(m.obs["sample"].unique()):
        sub = m[m.obs["sample"] == s].copy()
        ct = cg.ConsensusNMF(RUNS, f"tumour_{s}")
        if not ct.meta.get("factorize"):
            ct.run(sub, ks=[4, 5, 6, 7, 8, 9], n_restarts=30, device="auto", seed=14)
        kt = C.choose_k(ct.k_selection())
        pt = ct.saved_consensus(kt) or ct.consensus(kt)
        for q in pt.spectra_z.index:
            tprog[f"{s}_P{q}"] = list(pt.spectra_z.loc[q].sort_values(ascending=False).index[:50])
        print(s, "k", kt, flush=True)
    json.dump(tprog, open(os.path.join(OUT, "tumour_programs.json"), "w"))
    names = list(tprog)
    J = np.array([[len(set(tprog[x]) & set(tprog[y])) / len(set(tprog[x]) | set(tprog[y])) for y in names] for x in names])
    D = 1 - J; np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), t=0.8, criterion="distance")
    mp_rows, MP = [], {}
    for cl in sorted(set(lab)):
        mem = [names[i] for i in np.flatnonzero(lab == cl)]
        tum = {x.rsplit("_P", 1)[0] for x in mem}
        if len(tum) < 3:
            continue
        cnt = pd.Series([g for x in mem for g in tprog[x]]).value_counts()
        genes = list(cnt.index[:50])
        mid = f"MP{len(MP) + 1}"
        MP[mid] = genes
        h = C.enrich(genes, list(m.var_names), "MSigDB_Hallmark_2020", upper=True)
        mp_rows.append({"metaprogram": mid, "programs": len(mem), "tumours": len(tum), "top_genes": ", ".join(genes[:12]),
                        "hallmark": "; ".join(h[h.padj < 0.05].term.head(3)),
                        **{f"{gname}_genes": ", ".join(g for g in gl if g in genes) for gname, gl in GENES.items()}})
    MPT = pd.DataFrame(mp_rows)
    MPT.to_csv(os.path.join(OUT, "metaprograms.csv"), index=False)
    pm = []
    for p in Z.index:
        js = {mid: len(set(top[p][:50]) & set(g)) / len(set(top[p][:50]) | set(g)) for mid, g in MP.items()}
        best = max(js, key=js.get) if js else ""
        pm.append({"program": p, "best_metaprogram": best, "jaccard": round(js.get(best, 0), 3)})
    PM = pd.DataFrame(pm)
    PM.to_csv(os.path.join(OUT, "program_vs_metaprogram.csv"), index=False)
    PG = PG.merge(PM, on="program")
    PG.to_csv(os.path.join(OUT, "programs.csv"), index=False)
    # UMAP of malignant nuclei for figures
    b = C.standard_pipeline(m, resolution=0.6)
    cells = pd.DataFrame({"umap1": b.obsm["X_umap"][:, 0], "umap2": b.obsm["X_umap"][:, 1], "leiden": b.obs.leiden.astype(str).values,
                          "sample": b.obs["sample"].astype(str).values, "group": b.obs.group.astype(str).values}, index=b.obs_names).join(U)
    cells.to_parquet(os.path.join(OUT, "cells.parquet"))
    summ = {"malignant_nuclei": int(m.n_obs), "tumours": int(m.obs["sample"].nunique()), "k": k, "programs": len(Z),
            "tumour_programs": len(names), "metaprograms": len(MP),
            "programs_matching_a_metaprogram_J>=0.2": int((PM.jaccard >= 0.2).sum()),
            "hits": {a_: list(TT[(TT.test == a_) & TT.hit].program) for a_, _ in COMPS}}
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 80)
    print(json.dumps(summ, indent=1, default=float))
    print(PG.drop(columns=["hallmark_padj"]).to_string(index=False))
    print(MPT.to_string(index=False))


if __name__ == "__main__":
    main()
