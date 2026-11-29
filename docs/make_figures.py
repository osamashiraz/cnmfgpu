"""Figures of the documentation pages, drawn from the result tables in benchmarks/results/ and examples/.

    python docs/make_figures.py        (env cnmfgpu) -> docs/img/*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "benchmarks", "results")
EX = os.path.join(HERE, "..", "examples")
OUT = os.path.join(HERE, "img")
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GOOD, WARN, CRIT, GREY = "#0ca30c", "#fab219", "#d03b3b", "#b9b8b2"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "savefig.dpi": 200, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})
NAMES = {"pbmc3k": "PBMC 3k", "paul15": "paul15", "visium_lymph_node": "Visium lymph node", "baron_human": "Baron pancreas",
         "byrnes": "Byrnes E12–E17", "dilly": "Dilly KPC (all nuclei)"}
EXTRA = {"mouse_brain": "Xenium mouse brain (10x)", "mb_a": "Xenium mouse brain, GPU fit 1", "mb_b": "Xenium mouse brain, GPU fit 2"}   # not benchmark datasets


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def speed():
    T = pd.concat([pd.read_csv(os.path.join(RES, "speed.csv")),
                   pd.read_csv(os.path.join(RES, "speed_mouse_brain.csv"))])
    ds = list(T.dataset.unique())
    eng = list(T.engine.unique())
    nproc = [e for e in eng if e.startswith("sklearn_") and e != "sklearn_1"][0]
    order = ["sklearn_1", nproc, "torch_cpu", "gpu"]
    lab = {"sklearn_1": "cNMF (scikit-learn), 1 process", nproc: f"cNMF (scikit-learn), {nproc.split('_')[1]} processes",
           "torch_cpu": "cnmfgpu on the CPU", "gpu": "cnmfgpu on the GPU"}
    col = {"sklearn_1": GREY, nproc: YELLOW, "torch_cpu": AQUA, "gpu": BLUE}
    fig, axs = plt.subplots(1, len(ds), figsize=(3.4 * len(ds), 2.6), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, d in zip(axs, ds):
        t = T[T.dataset == d].set_index("engine").reindex(order)          # engines not timed on a dataset stay empty
        ax.barh(y, (t.minutes * 60).fillna(0), color=[col[e] for e in order], height=0.62)
        for yi, (e, r) in zip(y, t.iterrows()):
            sec = r.minutes * 60
            if np.isnan(sec):
                ax.text(0.6, yi, "not timed", va="center", color=INK2, fontsize=8.5)
            else:
                ax.text(sec * 1.12, yi, f"{sec / 60:.1f} min" if sec >= 120 else f"{sec:.0f} s" if sec >= 10 else f"{sec:.1f} s", va="center", color=INK, fontsize=8.5)
        t = t.dropna(subset=["minutes"])
        ax.set_xscale("log"); ax.set_xlim(0.5, T.minutes.max() * 60 * 9)
        ax.set_yticks(y, [lab[e] for e in order]); ax.tick_params(axis="y", length=0)
        r0 = t.iloc[0]
        ax.set_title(f"{ {**NAMES, **EXTRA}[d]}\n{int(r0.cells):,} x {int(r0.genes):,}, k = {int(r0.k)}", fontsize=9)
        ax.set_xlabel("Seconds for 30 restarts (log scale)")
        ax.grid(axis="x", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
    save(fig, "speed.png")


def labels():
    rows = []
    for d in NAMES:
        s = json.load(open(os.path.join(RES, d, "compare", "summary.json")))
        s["dataset"] = d
        rows.append(s)
    S = pd.DataFrame(rows).set_index("dataset")
    a_ = json.load(open(os.path.join(RES, "araujo", "summary.json")))       # compared with the paper's own clusters; no Leiden run
    S.loc["araujo", ["recovered", "partial", "missed", "ARI_dominant_program", "NMI_dominant_program", "ARI_leiden", "NMI_leiden"]] = [
        a_["clusters_auroc>=0.9"], a_["clusters_auroc_0.75-0.9"], a_["clusters_auroc<0.75"], a_["ARI_dominant_program_vs_paper_clusters"],
        a_["NMI_dominant_program_vs_paper_clusters"], np.nan, np.nan]
    star = {"visium_lymph_node", "byrnes"}
    y = np.arange(len(S))[::-1]
    names = [{**NAMES, "araujo": "Araujo lung tumours †"}[d] + (" *" if d in star else "") for d in S.index]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.4), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    left = np.zeros(len(S))
    for key, c, l in (("recovered", GOOD, "AUROC >= 0.9"), ("partial", WARN, "0.75–0.9"), ("missed", CRIT, "< 0.75")):
        v = S[key].to_numpy()
        axs[0].barh(y, v, left=left, color=c, height=0.6, label=l, edgecolor=SURF, linewidth=1.5)
        for yi, vi, li in zip(y, v, left):
            if vi:
                axs[0].text(li + vi / 2, yi, str(int(vi)), ha="center", va="center", color="white" if key != "partial" else INK, fontsize=8.5)
        left += v
    axs[0].set_yticks(y, names); axs[0].set_xlabel("Reference labels"); axs[0].set_title("Labels separated by some program")
    axs[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    for ax, a, b, t in ((axs[1], "ARI_leiden", "ARI_dominant_program", "ARI vs reference labels"), (axs[2], "NMI_leiden", "NMI_dominant_program", "NMI vs reference labels")):
        ax.barh(y + 0.19, S[a], 0.34, color=GREY, label="Leiden clusters")
        ax.barh(y - 0.19, S[b], 0.34, color=BLUE, label="Dominant program (cnmfgpu)")
        for yi, va, vb in zip(y, S[a], S[b]):
            ax.text((0 if va != va else va) + 0.015, yi + 0.19, "not run" if va != va else f"{va:.2f}", va="center", fontsize=7.5, color=INK2)
            ax.text(vb + 0.015, yi - 0.19, f"{vb:.2f}", va="center", fontsize=7.5, color=INK)
        ax.set_yticks(y, [""] * len(y)); ax.set_xlim(0, 1.12); ax.set_title(t); ax.tick_params(axis="y", length=0)
    axs[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(1.05, -0.2), ncol=2)
    fig.text(0.01, -0.2, "* no deposited labels: reference = Leiden clusters of the same data named by marker genes, so Leiden matches them by construction.\n"
             "† tumour cells only; reference = the paper's eight tumour-cell clusters; the standard pipeline was not run.",
             fontsize=8, color=INK2)
    save(fig, "labels.png")


def halves():
    ds = ["pbmc3k", "paul15", "visium_lymph_node"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.9), sharey=True)
    for ax, d in zip(axs, ds):
        h = pd.read_csv(os.path.join(RES, d, "split_halves.csv"))
        m = h.groupby("program").r.median().sort_values(ascending=False)
        ok = h.groupby("program").found.mean().loc[m.index] >= 0.8
        x = np.arange(len(m))
        ax.vlines(x, 0, m, color="#d9d8d2", lw=1)
        ax.scatter(x[ok.values], m[ok.values], s=42, color=BLUE, zorder=3, label="found in >= 80 % of splits", edgecolor=SURF, linewidth=1)
        ax.scatter(x[~ok.values], m[~ok.values], s=42, color=GREY, zorder=3, label="not found", edgecolor=SURF, linewidth=1)
        ax.axhline(0.7, color=INK2, lw=0.8, ls=(0, (4, 3)))
        ax.set_xticks(x, [f"P{p}" for p in m.index], fontsize=7.5); ax.set_ylim(0, 1)
        ax.set_title(f"{NAMES[d]}: {int(ok.sum())} of {len(m)} programs"); ax.set_xlabel("Program (sorted)")
    axs[0].set_ylabel("Half-vs-half r of gene scores\n(median of 5 random splits)")
    axs[0].text(len(pd.read_csv(os.path.join(RES, ds[0], "split_halves.csv")).program.unique()) - 0.6, 0.73, "cut-off 0.7", ha="right", fontsize=8, color=INK2)
    axs[2].legend(frameon=False, fontsize=8, loc="upper right")
    save(fig, "split_halves.png")


def engines():
    """GPU engine vs original cNMF: one point per program (r of gene scores), with the NVIDIA check as a summary row."""
    E = pd.read_csv(os.path.join(RES, "engine_agreement.csv"))
    for f, d in (("agreement_mouse_brain_kscan.csv", "mb_a"), ("agreement_mouse_brain_k30.csv", "mb_b")):      # two GPU fits (different restart seeds)
        E = pd.concat([E, pd.read_csv(os.path.join(RES, f))[["r", "mutual"]].assign(dataset=d)])
    G = pd.read_csv(os.path.join(RES, "colab_cuda_results.csv")).iloc[0]
    ds = ["paul15", "visium_lymph_node", "pbmc3k", "mb_a", "mb_b", "cuda"]
    lab = {**NAMES, **EXTRA, "pbmc3k": "PBMC 3k (Apple GPU)", "cuda": f"PBMC 3k ({G.gpu}, CUDA)"}
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.axvspan(0.99, 1.02, color="#e8f0fb", zorder=0)
    ax.text(0.985, -0.55, "r >= 0.99", ha="right", fontsize=8, color=INK2)
    rng = np.random.default_rng(0)
    for i, d in enumerate(ds):
        if d == "cuda":
            ax.text(0.5, i, "summary only:", ha="right", va="center", fontsize=8.5, color=INK2)
            ax.text(1.03, i, f"{int(G.gpu_vs_cnmf_mutual)} of {int(G.k)} mutual; {int(G.gpu_vs_cnmf_r099)} at r >= 0.99", va="center", fontsize=8.5, color=INK)
            continue
        e = E[E.dataset == d]
        yj = i + rng.uniform(-0.16, 0.16, len(e))
        ax.scatter(e.r[e.mutual], yj[e.mutual.values], s=34, color=BLUE, edgecolor=SURF, linewidth=1, zorder=3, label="matched program" if i == 0 else None)
        ax.scatter(e.r[~e.mutual], yj[~e.mutual.values], s=40, color=ORANGE, marker="D", edgecolor=SURF, linewidth=1, zorder=3,
                   label="no one-to-one match" if d == "pbmc3k" else None)
        ax.text(1.03, i, f"{int(e.mutual.sum())} of {len(e)} mutual; {int((e.r >= 0.99).sum())} at r >= 0.99", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(ds)), [lab[d] for d in ds]); ax.set_xlim(0, 1.02); ax.set_ylim(-0.7, len(ds) - 0.4); ax.invert_yaxis()
    ax.set_xlabel("r of gene scores, GPU engine vs original cNMF (one point per program)")
    ax.set_title("The GPU engine gives the same programs as original cNMF")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.93)); ax.grid(axis="x", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
    fig.text(0.01, -0.04, "Mismatches are at k near the stability cut-off; two GPU fits with different random starts differ from each other in the same way.",
             fontsize=8, color=INK2)
    save(fig, "engine_agreement.png")


def dilly():
    """Dilly KPC tumours, laid out like araujo(): recurring per-tumour programs against the paper's metaprograms (left), and mean
    usage per tumour of four pooled programs by treatment arm (right)."""
    D = os.path.join(RES, "dilly", "malignant")
    M = pd.read_csv(os.path.join(D, "metaprograms_vs_paper.csv"))
    T = pd.read_csv(os.path.join(D, "per_tumour_usage.csv"), index_col=0)
    paper = ["Cell cycle", "Hypoxia", "Classical", "Mesenchymal", "Neural-like progenitor", "pEMT"]
    name = {"Top2a": "Cycling", "Egln1": "Hypoxia", "Cftr": "Classical-like", "Hmga2": "Mesenchymal", "Rora": "Sox6 / Rora",
            "mt-Co3": "Mitochondrial / stress", "Itgb6": "Adhesion (Itga2, Cd44)", "Abcb1a": "Chr5 block (Cdk6, Abcb1)",
            "Col5a2": "Collagen RNA", "Ptprc": "Immune RNA", "Rps14": "Ribosomal"}
    M["name"] = [next((v for k, v in name.items() if k in g), g[:20]) for g in M.top_genes]
    order = ["Cycling", "Hypoxia", "Classical-like", "Mesenchymal", "Sox6 / Rora", "Mitochondrial / stress", "Adhesion (Itga2, Cd44)",
             "Chr5 block (Cdk6, Abcb1)", "Collagen RNA", "Immune RNA", "Ribosomal"]
    H = M.set_index("name").loc[order, paper]
    fig = plt.figure(figsize=(12.5, 5.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.45, 0.16, 1, 1], wspace=0.32, hspace=0.62)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(H, cmap="Blues", vmin=0, vmax=35, aspect="auto")
    for r_ in range(H.shape[0]):
        for c_ in range(H.shape[1]):
            v = H.iloc[r_, c_]
            if v >= 3:
                ax.text(c_, r_, str(int(v)), ha="center", va="center", fontsize=8.5, color="white" if v > 20 else INK)
    ax.set_yticks(range(len(H)), H.index, fontsize=8.5)
    ax.set_xticks(range(len(paper)), [p.replace("pEMT", "Partial EMT") for p in paper], rotation=35, ha="right", fontsize=8.5)
    ax.set_title("Programs recurring in >= 3 tumours (NMF per tumour)\nvs the paper's metaprograms (top-50 genes shared; >= 3 printed)")
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    arms = [("Early Vehicle", "Early\nvehicle"), ("Early MRTX1133", "Early\nMRTX1133"), ("Vehicle", "Vehicle"), ("MRTX1133 resistant", "Resistant")]
    PN = [("P10", "Cycling (Top2a, Mki67; Myc in 3421L)"), ("P15", "Hypoxia (Vegfa, Bnip3)"), ("P17", "Chr5 block (Cdk6, Abcb1)"), ("P19", "Chr9 block (Yap1, Birc2)")]
    for k, (p, title) in enumerate(PN):
        a = fig.add_subplot(gs[k // 2, 2 + k % 2])
        for x_, (g, _) in enumerate(arms):
            d = T[T.group == g]
            jit = np.linspace(-0.22, 0.22, len(d)) if len(d) > 1 else np.array([0.0])
            a.scatter(x_ + jit, d[p] * 100, s=28, color=INK2 if "Vehicle" in g else BLUE, linewidth=0, zorder=3)
        a.set_xticks(range(len(arms)), [l for _, l in arms] if k >= 2 else [""] * len(arms), fontsize=7.5)
        a.set_title(title, fontsize=9.5)
        a.set_ylim(bottom=0)
        a.grid(axis="y", color="#e7e6e2", lw=0.8)
        a.set_axisbelow(True)
        if k % 2 == 0:
            a.set_ylabel("Usage, % (tumour mean)")
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
    fig.text(0.9, 0.99, "pooled fit of all malignant nuclei; one point per tumour sample (17 samples, 16 mice)", ha="right", va="bottom", fontsize=8, color=INK2)
    save(fig, "dilly.png")


def metaprogram_members():
    """Per-tumour programs grouped into metaprograms, as in benchmarks/run_dilly_malignant.py (Jaccard of top-50 genes, >= 3 tumours)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    tp = json.load(open(os.path.join(RES, "dilly", "malignant", "tumour_programs.json")))
    names = list(tp)
    J = np.array([[len(set(tp[x]) & set(tp[y])) / len(set(tp[x]) | set(tp[y])) for y in names] for x in names])
    D = 1 - J
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), t=0.8, criterion="distance")
    out = []
    for cl in sorted(set(lab)):
        tum = {names[i].rsplit("_P", 1)[0] for i in np.flatnonzero(lab == cl)}
        if len(tum) >= 3:
            out.append(tum)
    return out


def tumour():
    D = os.path.join(RES, "dilly", "malignant")
    PT = pd.read_csv(os.path.join(D, "per_tumour_usage.csv"), index_col=0)
    R = pd.read_csv(os.path.join(D, "chr5_region_per_tumour.csv"), index_col=0)      # benchmarks/dilly_chr5_region.py
    order = ["Early Vehicle", "Early MRTX1133", "Vehicle", "MRTX1133 resistant"]
    PT = PT.sort_values("group", key=lambda s: s.map(order.index), kind="stable")
    mem = metaprogram_members()
    # index in metaprograms.csv, name, genes shown, kind: 1 tumour-cell state, 2 genomic block, 0 other cells or unresolved; names of the first six from the paper's Table S8 (results/dilly/malignant/metaprograms_vs_paper.csv)
    MPS = [(6, "Cell cycle", "Top2a, Diaph3, Cit", 1), (7, "Hypoxia", "Vegfa, Slc2a1, Ndrg1", 1), (2, "Classical", "Cftr, Prom1, Mecom", 1),
           (10, "Mesenchymal", "Hmga2, Zeb1", 1), (5, "Neural-like progenitor", "Rora, Pkhd1, Sox6", 1),
           (1, "Partial EMT", "S100a6, Krt8, mt-Co1", 1), (9, "Adhesion", "Itga2, Itgb6, Cd44", 1),
           (8, "Chr5 gene block", "Cdk6, Abcb1a, Abcb1b", 2), (4, "Collagen / matrix", "Col5a2, Slit3, Col8a1", 0),
           (3, "Macrophage genes", "Ptprc, Dock2, Ctss", 0), (0, "Ribosomal", "Rps, Rpl", 0)]
    COL = {1: BLUE, 2: ORANGE, 0: GREY}
    T = list(PT.index)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10.5, 6.0), sharex=True, gridspec_kw={"height_ratios": [len(MPS), 1.3], "hspace": 0.16})
    for r, (i, name, genes, kind) in enumerate(MPS):
        ax.axhline(r, color="#e7e6e2", lw=0.8, zorder=0)
        xs = [T.index(t) for t in mem[i] if t in T]
        ax.scatter(xs, [r] * len(xs), s=80, color=COL[kind], zorder=2)
    ax.set_yticks(range(len(MPS)), [f"{n}  ({g})" for _, n, g, _ in MPS], fontsize=8.5)
    ax.set_ylim(len(MPS) - 0.5, -0.5)
    ax.set_title("Programs found again in at least 3 tumours (NMF run inside each tumour's malignant nuclei)", pad=24)
    fig.text(0.9, 0.0, "blue: tumour-cell state (the first six are the paper's metaprograms)    orange: block of neighbouring genes    grey: other cells or unresolved",
             ha="right", va="top", fontsize=8, color=INK2)
    v = R.pct_high.reindex(T).values
    bx.imshow(v[None, :], cmap="Oranges", vmin=0, vmax=40, aspect="auto")
    for j, x in enumerate(v):
        if x >= 1:
            bx.text(j, 0, f"{x:.0f}" if x >= 10 else f"{x:.1f}", ha="center", va="center", fontsize=8, color="white" if x > 25 else INK)
    bx.set_yticks([0], ["% of nuclei"], fontsize=8.5)
    bx.set_title("Without NMF: nuclei with the chr5 region (40 genes) above 3x the median  (values >= 1 % printed)")
    bx.set_xticks(range(len(T)), [t.replace("KPC_", "") for t in T], rotation=55, ha="right", fontsize=8)
    cuts = np.cumsum(PT.group.value_counts().reindex(order).values)
    for a in (ax, bx):
        for b in cuts[:-1]:
            a.axvline(b - 0.5, color=INK2, lw=0.8)
        for s in a.spines.values():
            s.set_visible(False)
        a.tick_params(length=0)
    for lo, hi, g in zip(np.r_[0, cuts[:-1]], cuts, order):
        ax.text((lo + hi - 1) / 2, -0.7, g.replace("MRTX1133 resistant", "MRTX1133-resistant"), ha="center", va="bottom", fontsize=8.5, color=INK)
    save(fig, "dilly_tumour_programs.png")


def araujo():
    D = os.path.join(RES, "araujo")
    T = pd.read_csv(os.path.join(D, "per_tumour_usage.csv"), index_col=0)
    B = pd.read_csv(os.path.join(D, "usage_by_paper_cluster.csv"), index_col=0)
    PN = {"P5": "Mucinous", "P4": "Interferon / MHC I", "P3": "Glycolysis / Hmga1", "P6": "Cycling", "P2": "Club / alveolar", "P1": "Depth (long genes)"}
    other = [c for c in B.columns if c.startswith("P") and c not in PN]
    arms = [("Vehicle_D7", "Vehicle"), ("G12C(OFF)i_D7", "Sotorasib"), ("G12C(ON)i_D7", "G12C(ON)i"), ("G12C(ON)iSHP2i_D7", "G12C(ON)i\n+ SHP2i"),
            ("RASMULTIi_D7", "Multi-RASi"), ("G12C(ON)iRASMULTIi_D7", "G12C(ON)i\n+ multi-RASi"), ("DrugRelease", "Drug\nrelease"),
            ("RASMULTIiRechallenged", "Multi-RASi\nrechallenge")]
    fig = plt.figure(figsize=(12.5, 5.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.55, 0.16, 1, 1], wspace=0.32, hspace=0.62)
    ax = fig.add_subplot(gs[:, 0])
    M = B[list(PN)].copy()
    M["other"] = B[other].sum(1)
    M = M.rename(columns={**PN, "other": "Other cell types"}) * 100
    order = ["TumorCells8", "TumorCells4", "TumorCells3", "TumorCells2", "TumorCells1", "TumorCells6", "TumorCells5", "TumorCells7"]
    M = M.loc[order]
    ax.imshow(M, cmap="Blues", vmin=0, vmax=75, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iloc[i, j]
            if v >= 5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 45 else INK)
    desc = {"TumorCells8": "TC8  mucinous", "TumorCells4": "TC4  inflammatory", "TumorCells3": "TC3  proliferative", "TumorCells2": "TC2  vehicle, high MAPK",
            "TumorCells1": "TC1", "TumorCells6": "TC6", "TumorCells5": "TC5", "TumorCells7": "TC7"}
    ax.set_yticks(range(len(M)), [f"{desc[c]}   ({B.median_counts[c] / 1000:.0f}k counts)" for c in M.index], fontsize=8.5)
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=40, ha="right", fontsize=8.5)
    ax.set_title("The paper's tumour-cell clusters (rows; its description)\nvs program usage (% of the cell, mean; >= 5 printed)")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    for k, p in enumerate(["P5", "P4", "P3", "P6"]):
        a = fig.add_subplot(gs[k // 2, 2 + k % 2])
        for x, (g, _) in enumerate(arms):
            d = T[T.group == g]
            big = d.tumour_cells >= 200
            jit = np.linspace(-0.22, 0.22, len(d)) if len(d) > 1 else [0]
            a.scatter(x + np.array(jit)[big.values], d[p][big] * 100, s=26, color=BLUE if g != "Vehicle_D7" else INK2, zorder=3, linewidth=0)
            a.scatter(x + np.array(jit)[~big.values], d[p][~big] * 100, s=26, facecolor="none", edgecolor=BLUE, linewidth=1, zorder=3)
        a.set_xticks(range(len(arms)), [l for _, l in arms] if k >= 2 else [""] * len(arms), rotation=50, ha="right", fontsize=7.5, rotation_mode="anchor")
        a.set_title(PN[p], fontsize=9.5)
        a.set_ylim(bottom=0)
        a.grid(axis="y", color="#e7e6e2", lw=0.8)
        a.set_axisbelow(True)
        if k % 2 == 0:
            a.set_ylabel("Usage, % (tumour mean)")
    fig.text(0.9, 0.99, "one point per tumour; open = fewer than 200 tumour cells (not tested)", ha="right", va="bottom", fontsize=8, color=INK2)
    save(fig, "araujo.png")


def tenx():
    D = os.path.join(RES, "tenx")
    order = [("xenium_pancreas_healthy", "Pancreas, healthy (Xenium 377)"), ("xenium_pancreas_ffpe", "Pancreas, second section (Xenium 377)"),
             ("xenium_pdac", "Pancreatic cancer (Xenium 474)"), ("xenium_colon_cancer", "Colon cancer (Xenium 425)"),
             ("xenium_lung_cancer", "Lung cancer (Xenium 377)"), ("xenium5k_lung_cancer", "Lung cancer (Xenium 5K)"),
             ("visium11_crc", "Colorectal cancer (Visium 11 mm)"), ("visium_crc", "Colorectal cancer (Visium)"), ("visium11_lung_cancer", "Lung cancer (Visium 11 mm)"),
             ("visiumhd_pancreas", "Pancreas (Visium HD, 8 µm bins)"), ("visiumhd_crc", "Colorectal cancer (Visium HD, 8 µm bins)")]
    S = pd.DataFrame({d: json.load(open(os.path.join(D, d, "summary.json"))) for d, _ in order}).T
    y = np.arange(len(S))[::-1]
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.3, 0.8, 0.9], "wspace": 0.12})
    left = np.zeros(len(S))
    for key, c, l in (("clusters_auroc>=0.9", GOOD, "AUROC >= 0.9"), ("clusters_auroc_0.75-0.9", WARN, "0.75–0.9"), ("clusters_auroc<0.75", CRIT, "< 0.75")):
        v = S[key].astype(float).to_numpy()
        axs[0].barh(y, v, left=left, color=c, height=0.6, label=l, edgecolor=SURF, linewidth=1.5)
        for yi, vi, li in zip(y, v, left):
            if vi:
                axs[0].text(li + vi / 2, yi, str(int(vi)), ha="center", va="center", color="white" if key != "clusters_auroc_0.75-0.9" else INK, fontsize=8.5)
        left += v
    axs[0].set_yticks(y, [n for _, n in order]); axs[0].set_xlabel("10x graph-based clusters"); axs[0].set_title("10x clusters separated by some program")
    axs[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    v = S["programs_without_a_cluster_auroc<0.75"].astype(float).to_numpy()
    axs[1].barh(y, v, color=BLUE, height=0.6)
    for yi, vi, k in zip(y, v, S.k):
        axs[1].text(vi + 0.3, yi, f"{int(vi)} of {int(k)}", va="center", fontsize=8.5, color=INK)
    axs[1].set_yticks(y, [""] * len(y)); axs[1].set_xlim(0, v.max() * 1.45); axs[1].set_xlabel("Programs"); axs[1].set_title("Programs with no cluster")
    m = S.minutes_factorisation.astype(float).to_numpy()
    axs[2].barh(y, m, color=GREY, height=0.6)
    for yi, mi, n, g in zip(y, m, S.cells_fitted, S.k_grid):
        axs[2].text(mi + 0.5, yi, f"{mi:.1f} min · {int(n):,} · {len(g)} k", va="center", fontsize=8, color=INK)
    axs[2].set_yticks(y, [""] * len(y)); axs[2].set_xlim(0, m.max() * 2.2); axs[2].set_xlabel("Minutes, laptop GPU"); axs[2].set_title("Time for the whole scan over k")
    for a in axs[1:]:
        a.tick_params(axis="y", length=0)
    save(fig, "tenx.png")


def shines():
    """What clusters show, and what programs add: three paired panels from the benchmark data."""
    from matplotlib.colors import to_rgb
    D = os.path.join(RES, "shines")
    CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f5bd6", "#d6457a", "#4fb3c9", "#7a6a55"]
    fig, AX = plt.subplots(2, 3, figsize=(17.0, 10.0), gridspec_kw={"hspace": 0.42, "wspace": 0.3})
    ax = AX.T                                                   # ax[example, 0] = clustering, ax[example, 1] = programs
    fig.text(0.075, 0.70, "What clustering shows", rotation=90, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.075, 0.28, "What NMF programs add", rotation=90, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    for k_, h_ in enumerate(["1  A differentiation gradient", "2  A tissue section", "3  Tumours from many animals"]):
        fig.text(0.24 + k_ * 0.272, 0.955, h_, ha="center", fontsize=13, fontweight="bold", color=INK)

    def clean(a):
        a.set_xticks([]); a.set_yticks([])
        for s_ in a.spines.values():
            s_.set_visible(False)

    def cats(a, x, y, lab, s, title):
        top = pd.Series(lab).value_counts().index[:len(CAT)]
        a.scatter(x, y, s=s, color="#d9dcdf", linewidth=0, rasterized=True)
        for c_, k in zip(CAT, top):
            m = lab == k
            a.scatter(x[m], y[m], s=s, color=c_, linewidth=0, rasterized=True)
        a.set_title(title, fontsize=10.5)
        clean(a)

    # 1 paul15: Leiden clusters vs three overlapping erythroid programs
    P = pd.read_csv(os.path.join(D, "paul15_umap.csv"))
    x, y = P.umap1.to_numpy(), P.umap2.to_numpy()
    cats(ax[0, 0], x, y, P.leiden.astype(str).to_numpy(), 6, "paul15 bone marrow: Leiden clusters\ncut the erythroid branch into steps")
    a = ax[0, 1]
    cols = np.array([to_rgb(BLUE), to_rgb(YELLOW), to_rgb(ORANGE)])
    W_ = P[["P5", "P1", "P4"]].to_numpy()
    tot = W_.sum(1, keepdims=True)
    rgb = (W_ @ cols) / np.maximum(tot, 1e-9)
    alpha = np.clip(tot.ravel() * 1.3, 0, 1)
    rgb = rgb * alpha[:, None] + np.array(to_rgb("#d9dcdf")) * (1 - alpha[:, None])
    o = np.argsort(alpha)
    a.scatter(x[o], y[o], s=6, c=rgb[o], linewidth=0, rasterized=True)
    for c_, nm in zip(cols, ["Gata2 / Apoe (early)", "Car1 (middle)", "Hba-a2 (late)"]):
        a.scatter([], [], s=30, color=c_, label=nm)
    a.legend(frameon=False, fontsize=8, loc="lower left")
    a.set_title("Three erythroid programs that overlap\nand hand over smoothly (other cells grey)", fontsize=10.5)
    clean(a)

    # 2 colon cancer section: 10x clusters vs a program spread over clusters, and rare cells
    Z = pd.read_csv(os.path.join(D, "colon_zoom.csv"))
    x, y = Z.x.to_numpy(), -Z.y.to_numpy()
    cats(ax[1, 0], x, y, Z.cluster.astype(str).to_numpy(), 1.6, f"Colon cancer, 1.2 mm of tissue: {Z.cluster.nunique()} 10x clusters\n(8 largest in colour, the rest grey)")
    a = ax[1, 1]
    v = Z.stem_like_P3.to_numpy()
    o = np.argsort(v)
    a.scatter(x[o], y[o], s=1.6, c=v[o], cmap="Blues", vmin=0, vmax=0.6, linewidth=0, rasterized=True)
    r = Z.enteroendocrine_P20.to_numpy() >= 0.25
    a.scatter(x[r], y[r], s=16, color=ORANGE, edgecolor="white", linewidth=0.4, label=f"enteroendocrine program ({int(r.sum())} cells)")
    a.legend(frameon=False, fontsize=8, loc="lower left")
    SP = pd.read_csv(os.path.join(D, "colon_small_programs.csv")).set_index("program")
    a.set_title(f"A stem-like program (LGR5, ASCL2) follows the glands;\nin the whole section 80 % of its cells sit in {int(SP.loc['P3', 'clusters_holding_80pct'])} clusters.\n"
                f"Enteroendocrine cells (orange) have no cluster: {int(SP.loc['P20', 'clusters_holding_80pct'])} clusters",
                fontsize=10.5)
    clean(a)
    a.text(0.99, 0.01, "blue: stem-like program usage", transform=a.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)

    # 3 Dilly tumours: pooled clustering of malignant cells vs per-tumour programs
    S = pd.read_csv(os.path.join(D, "dilly_pooled_share.csv")).sort_values("top_tumour_share", ascending=False)
    a = ax[2, 0]
    a.bar(range(len(S)), S.top_tumour_share * 100, color=[ORANGE if s >= 0.3 else GREY for s in S.top_tumour_share], width=0.75)
    a.axhline(100 / 17, color=INK2, lw=0.8, ls="--")
    a.text(-0.4, 100 / 17 + 1.5, "even share across 17 tumours", fontsize=8, color=INK2)
    a.set_xticks([]); a.set_ylabel("% of the program from its top tumour")
    a.set_title(f"KPC tumours, malignant cells pooled:\n{int((S.top_tumour_share >= 0.3).sum())} of {len(S)} programs are mostly one tumour",
                fontsize=10.5)
    for s_ in ("top", "right"):
        a.spines[s_].set_visible(False)
    a = ax[2, 1]
    M = pd.read_csv(os.path.join(RES, "dilly", "malignant", "metaprograms_vs_paper.csv"))
    paper = ["Cell cycle", "Hypoxia", "Classical", "Mesenchymal", "Neural-like progenitor", "pEMT"]
    best = M[paper].max().reindex(paper)
    yy = np.arange(len(paper))[::-1]
    a.barh(yy, best.values, color=BLUE, height=0.6)
    for yi, v_ in zip(yy, best.values):
        a.text(v_ + 0.6, yi, f"{int(v_)} of 50 genes", va="center", fontsize=8.5, color=INK)
    a.set_yticks(yy, [p.replace("pEMT", "Partial EMT").replace("Neural-like progenitor", "Neural-like") for p in paper], fontsize=9)
    a.set_xlim(0, 50); a.set_xlabel("Top genes shared with the paper's metaprogram")
    a.set_title("NMF inside each tumour, then shared across tumours:\nall six of the paper's metaprograms come back", fontsize=10.5)
    for s_ in ("top", "right"):
        a.spines[s_].set_visible(False)
    save(fig, "shines.png")


def states():
    f = os.path.join(EX, "states_baron_checks.csv")
    if not os.path.exists(f):
        print("skip states (run examples/build_examples.py --execute 02 first)")
        return
    T = pd.read_csv(f)
    def cls(s):
        s = s if isinstance(s, str) else ""
        for key, name in (("other cell type", "another cell type's genes"), ("one sample", "one donor"), ("depth", "follows depth"),
                          ("rare", "rare (< 1 % of cells)"), ("not replicated", "not found when donors are fitted alone"),
                          ("untested", "replication untested (one usable donor)")):
            if key in s:
                return name
        return "no flag (candidate state)"
    T["class"] = T["flags"].map(cls)
    cats = ["no flag (candidate state)", "another cell type's genes", "one donor", "follows depth", "rare (< 1 % of cells)",
            "not found when donors are fitted alone", "replication untested (one usable donor)"]
    col = dict(zip(cats, [BLUE, AQUA, ORANGE, "#e87ba4", GREY, YELLOW, "#d9d8d2"]))
    C = T.groupby(["cell type", "class"]).size().unstack(fill_value=0).reindex(columns=cats, fill_value=0)
    n = T.groupby("cell type").size()
    C = C.loc[n.index]
    fig, ax = plt.subplots(figsize=(7.6, 0.5 * len(C) + 1.5))
    y = np.arange(len(C))[::-1]
    left = np.zeros(len(C))
    for c in cats:
        v = C[c].to_numpy()
        ax.barh(y, v, left=left, color=col[c], height=0.6, edgecolor=SURF, linewidth=1.5, label=c if v.sum() or c == cats[0] else None)
        for yi, vi, li in zip(y, v, left):
            if vi:
                ax.text(li + vi / 2, yi, str(int(vi)), ha="center", va="center", fontsize=8.5, color="white" if c in (cats[0], cats[2]) else INK)
        left += v
    ax.set_yticks(y, [f"{t} (k = {k})" for t, k in zip(C.index, n)]); ax.set_xlabel("Programs found inside the cell type"); ax.tick_params(axis="y", length=0)
    ax.set_title("Baron pancreas: programs found inside each cell type, by the first check they fail")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2)
    save(fig, "states_baron.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (speed, labels, halves, engines, dilly, tumour, araujo, tenx, shines, states):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
