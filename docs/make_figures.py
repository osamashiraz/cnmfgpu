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
    star = {"visium_lymph_node", "byrnes"}
    y = np.arange(len(S))[::-1]
    names = [NAMES[d] + (" *" if d in star else "") for d in S.index]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.0), gridspec_kw={"width_ratios": [1.25, 1, 1]})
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
            ax.text(va + 0.015, yi + 0.19, f"{va:.2f}", va="center", fontsize=7.5, color=INK2)
            ax.text(vb + 0.015, yi - 0.19, f"{vb:.2f}", va="center", fontsize=7.5, color=INK)
        ax.set_yticks(y, [""] * len(y)); ax.set_xlim(0, 1.12); ax.set_title(t); ax.tick_params(axis="y", length=0)
    axs[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(1.05, -0.2), ncol=2)
    fig.text(0.01, -0.2, "* no deposited labels: reference = Leiden clusters of the same data named by marker genes, so Leiden matches them by construction.",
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
    E = pd.read_csv(os.path.join(RES, "engine_agreement.csv"))
    for f, d in (("agreement_mouse_brain_kscan.csv", "mb_a"), ("agreement_mouse_brain_k30.csv", "mb_b")):      # two GPU fits (different restart seeds)
        E = pd.concat([E, pd.read_csv(os.path.join(RES, f))[["r", "mutual"]].assign(dataset=d)])
    ds = ["paul15", "visium_lymph_node", "pbmc3k", "mb_a", "mb_b"]
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    rng = np.random.default_rng(0)
    for i, d in enumerate(ds):
        e = E[E.dataset == d]
        yj = i + rng.uniform(-0.16, 0.16, len(e))
        ax.scatter(e.r[e.mutual], yj[e.mutual.values], s=34, color=BLUE, edgecolor=SURF, linewidth=1, zorder=3, label="mutual best match" if i == 0 else None)
        ax.scatter(e.r[~e.mutual], yj[~e.mutual.values], s=34, color=ORANGE, marker="D", edgecolor=SURF, linewidth=1, zorder=3, label="no mutual match" if d == "pbmc3k" else None)
        ax.text(1.03, i, f"{int(e.mutual.sum())} of {len(e)} mutual; {int((e.r >= 0.99).sum())} at r >= 0.99", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(ds)), [{**NAMES, **EXTRA}[d] for d in ds]); ax.set_xlim(0, 1.02); ax.set_ylim(-0.6, len(ds) - 0.4); ax.invert_yaxis()
    ax.set_xlabel("r of gene scores, GPU engine vs original cNMF (one point per program)")
    ax.set_title("Same programs from both engines?")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(axis="x", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
    save(fig, "engine_agreement.png")


def dilly():
    PT = pd.read_csv(os.path.join(RES, "dilly", "malignant", "per_tumour_usage.csv"), index_col=0)
    P = pd.read_csv(os.path.join(RES, "dilly", "malignant", "programs.csv")).set_index("program")
    order = ["Early Vehicle", "Early MRTX1133", "Vehicle", "MRTX1133 resistant"]
    PT = PT.sort_values("group", key=lambda s: s.map(order.index), kind="stable")
    progs = [c for c in PT.columns if c.startswith("P")]
    M = PT[progs]
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.6, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iloc[i, j]
            if v >= 0.1:
                ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=7, color="white" if v > 0.35 else INK)
    ax.set_xticks(range(len(progs)), [f"{p}  " + " ".join(P.top_genes[p].split(", ")[:2]) for p in progs], rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(len(M)), [f"{s.replace('KPC_', '')}  {g}" for s, g in zip(M.index, PT.group)], fontsize=8)
    for b in np.cumsum(PT.group.value_counts().reindex(order).values)[:-1]:
        ax.axhline(b - 0.5, color=INK, lw=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    plt.colorbar(im, ax=ax, shrink=0.6, pad=0.015, label="Mean usage in the sample's malignant nuclei")
    ax.set_title("Dilly KPC tumours: the 20 pooled malignant programs, per tumour sample (values >= 0.10 printed)")
    save(fig, "dilly_per_tumour.png")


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
    for f in (speed, labels, halves, engines, dilly, tumour, araujo, tenx, states):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
