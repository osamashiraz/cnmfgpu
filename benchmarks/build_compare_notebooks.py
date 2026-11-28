"""
build_compare_notebooks.py — write and execute the 'standard analysis vs cnmfgpu' notebooks (one per dataset + an overview).

Each notebook: published findings -> standard pipeline (UMAP, Leiden, marker dotplot) -> cnmfgpu programs -> comparison (AUROC heatmap,
label table, ARI) -> Agreement / Missed / Novel -> dataset-specific views. Results come from run_compare.py (and run_dilly_malignant.py);
text from notebook_text.py.

    python build_compare_notebooks.py [dataset ...]       (env cnmfgpu; default: all datasets with results)
"""
import os
import sys

import nbformat as nbf
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from notebook_text import TEXT  # noqa: E402

OUT = os.path.join(HERE, "notebooks")
ORDER = ["pbmc3k", "paul15", "visium_lymph_node", "baron_human", "byrnes", "dilly"]

SETUP = """import json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scanpy as sc, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
HERE = os.path.abspath("..")
sys.path.insert(0, HERE)
import compare_lib as C
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.titlesize": 12, "figure.dpi": 100})
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 200)
DS = %r
R = os.path.join(HERE, "results", DS, "compare")
cells = pd.read_parquet(os.path.join(R, "cells.parquet"))
progs = [c for c in cells.columns if c.startswith("P") and c[1:].isdigit()]
summary = json.load(open(os.path.join(R, "summary.json")))
labels = pd.read_csv(os.path.join(R, "labels.csv"))
programs = pd.read_csv(os.path.join(R, "programs.csv"))
auc = pd.read_csv(os.path.join(R, "auc.csv"), index_col=0)
mean_usage = pd.read_csv(os.path.join(R, "mean_usage.csv"), index_col=0)
ksel = pd.read_csv(os.path.join(R, "k_selection.csv"))
top_genes = json.load(open(os.path.join(R, "program_top_genes.json")))
print(f"{DS}: {len(cells):,} cells, k = {summary['k']}, {len(progs)} programs, {summary['labels']} labels")"""

STANDARD = """# expression for marker plots (same cells as the comparison run)
a = C.load(DS)
a = a[a.obs_names.isin(cells.index)].copy()
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
a.obs["label"] = cells.loc[a.obs_names, "label"].astype("category").values
a.obs["leiden"] = cells.loc[a.obs_names, "leiden"].astype(str).astype("category").values
a.obsm["X_umap"] = cells.loc[a.obs_names, ["umap1", "umap2"]].to_numpy()
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sc.pl.umap(a, color="label", ax=ax[0], show=False, frameon=False, title="Reference labels", legend_fontsize=8)
sc.pl.umap(a, color="leiden", ax=ax[1], show=False, frameon=False, title=f"Standard pipeline: Leiden ({a.obs.leiden.nunique()} clusters)",
           legend_loc="on data", legend_fontsize=7)
plt.tight_layout(); plt.show()"""

DOTPLOT = """MARKERS = %r
genes = [g for g in MARKERS if g in a.var_names]
sc.pl.dotplot(a, genes, groupby="label", standard_scale="var", figsize=(max(6, 0.38 * len(genes) + 3), 0.32 * a.obs.label.nunique() + 1.5))"""

LEIDEN_MARKERS = """lm = json.load(open(os.path.join(R, "label_markers.json")))
display(pd.DataFrame({k: ", ".join(v[:12]) for k, v in lm.items()}, index=["top Wilcoxon markers (standard)"]).T)"""

KSEL = """fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(ksel.k, ksel.stability, "o-", color="k"); ax.axhline(0.8, ls="--", c="grey", lw=0.8)
ax.axvline(summary["k"], c="tab:red", lw=1); ax.set_xlabel("k"); ax.set_ylabel("Stability (silhouette)")
ax.set_title(f"cnmfgpu k selection (chosen k = {summary['k']})"); plt.tight_layout(); plt.show()
display(programs[["program", "top_genes", "mean_usage", "best_label", "auroc", "class", "hallmark"]])"""

USAGE_UMAP = """n = len(progs); cols = 6; rows = int(np.ceil(n / cols))
fig, axs = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.5))
for ax, p in zip(axs.ravel(), progs):
    o = np.argsort(cells[p].to_numpy())
    ax.scatter(cells.umap1.to_numpy()[o], cells.umap2.to_numpy()[o], c=cells[p].to_numpy()[o], s=1, cmap="viridis", vmin=0,
               vmax=max(np.quantile(cells[p], 0.995), 0.1), rasterized=True)
    ax.set_title(f"{p}: " + ", ".join(top_genes[p][:3]), fontsize=8); ax.axis("off")
for ax in axs.ravel()[n:]: ax.axis("off")
plt.suptitle("Program usage on the standard UMAP", y=1.0); plt.tight_layout(); plt.show()"""

HEATMAP = """lab_order = labels.label.tolist()
prog_order = sorted(progs, key=lambda p: (lab_order.index(auc.loc[p].idxmax()) if auc.loc[p].idxmax() in lab_order else 99, -auc.loc[p].max()))
fig, ax = plt.subplots(1, 2, figsize=(15, 0.35 * len(prog_order) + 2))
sns.heatmap(auc.loc[prog_order, lab_order], cmap="RdBu_r", center=0.5, vmin=0, vmax=1, ax=ax[0], cbar_kws={"label": "AUROC"},
            yticklabels=[f"{p} ({', '.join(top_genes[p][:2])})" for p in prog_order])
ax[0].set_title("Program usage separates label (AUROC, one label vs rest)")
sns.heatmap(mean_usage.loc[lab_order, prog_order].T, cmap="Greys", vmin=0, vmax=1, ax=ax[1], cbar_kws={"label": "Mean usage"},
            yticklabels=False)
ax[1].set_title("Mean program usage within each label")
plt.tight_layout(); plt.show()"""

LABEL_TABLE = """display(labels[["label", "cells", "best_program", "auroc", "status", "marker_overlap", "shared_markers", "programs_used_inside"]])
m = pd.DataFrame({"standard (Leiden)": [summary["ARI_leiden"], summary["NMI_leiden"], summary["leiden_clusters"]],
                  "cnmfgpu (dominant program)": [summary["ARI_dominant_program"], summary["NMI_dominant_program"], summary["k"]]},
                 index=["ARI vs labels", "NMI vs labels", "# groups"])
display(m)
print({k: summary[k] for k in ["recovered", "partial", "missed", "programs_cell_type", "programs_sub_state", "programs_shared"]})"""

EXTRA = {}
EXTRA["pbmc3k"] = [("md", "### Mixtures inside labels\nCD8 T cells and dendritic cells as mixtures of programs (mean usage per label)."),
                   ("code", """display(mean_usage.loc[["CD4 T cells", "CD8 T cells", "NK cells", "Dendritic cells"]].round(2))""")]
EXTRA["paul15"] = [("md", "### Erythroid gradient\nEarly vs late erythroid program usage across the paper's 19 clusters (erythroid C1-C7)."),
                   ("code", """pc = sc.datasets.paul15().obs["paul15_clusters"].astype(str)
cl = pc.reindex(cells.index)
ery = [p for p in progs if top_genes[p][0] in ("Car1", "Hba-a2") or "Hba-a2" in top_genes[p][:3] or "Car1" in top_genes[p][:3]]
d = cells[ery].groupby(cl.values).mean().round(2)
display(d.loc[[i for i in d.index if "Ery" in i or "MEP" in i]].sort_index(key=lambda s: s.str.extract(r"(\\d+)")[0].astype(int)))""")]
EXTRA["visium_lymph_node"] = [("md", "### Programs in tissue space\nSpot usage on tissue coordinates (the cnmfgpu view of the section)."),
                              ("code", """n = len(progs); cols = 6; rows = int(np.ceil(n / cols))
fig, axs = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.6))
for ax, p in zip(axs.ravel(), progs):
    ax.scatter(cells.x, -cells.y, c=cells[p], s=3, cmap="magma", vmin=0, vmax=max(np.quantile(cells[p], 0.995), 0.1), rasterized=True)
    ax.set_title(f"{p}: " + ", ".join(top_genes[p][:3]), fontsize=8); ax.set_aspect("equal"); ax.axis("off")
for ax in axs.ravel()[n:]: ax.axis("off")
plt.tight_layout(); plt.show()
fig, ax = plt.subplots(figsize=(5, 5))
for l, g in cells.groupby("label"):
    ax.scatter(g.x, -g.y, s=6, label=l)
ax.set_aspect("equal"); ax.axis("off"); ax.legend(markerscale=4, fontsize=7, bbox_to_anchor=(1, 1)); ax.set_title("Standard: annotated Leiden clusters")
plt.show()""")]
EXTRA["baron_human"] = [("md", """### Donor dependence of programs
Share of each program's total usage contributed by each donor, versus each donor's share of cells. A program carried mostly by one donor
(e.g. a beta 'sub-state') can be donor biology or batch; with 4 donors it cannot be resolved."""),
                        ("code", """share = cells.groupby("batch")[progs].sum() / cells[progs].sum()
share["cells (share)"] = cells.batch.value_counts(normalize=True)
fig, ax = plt.subplots(figsize=(13, 3.6))
sns.heatmap(share.T.round(2).T, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax, cbar=False,
            xticklabels=[f"{p} ({top_genes[p][0]})" if p in top_genes else p for p in share.columns])
ax.set_title("Share of program usage by donor"); plt.tight_layout(); plt.show()
beta = cells[cells.label == "beta"]
display(beta.groupby("batch")[progs].mean().round(2).loc[:, lambda d: d.max() > 0.05])""")]
EXTRA["byrnes"] = [("md", "### Developmental dynamics\nMean program usage per stage (E12.5, E14.5, E17.5), all cells and the mesenchyme."),
                   ("code", """st = cells.groupby("stage")[progs].mean()
fig, ax = plt.subplots(figsize=(13, 2.5))
sns.heatmap(st, cmap="Greys", ax=ax, xticklabels=[f"{p} ({top_genes[p][0]})" for p in progs]); ax.set_title("Mean usage per stage (all cells)")
plt.tight_layout(); plt.show()
mes = cells[cells.label == "Mesenchyme"]
display(mes.groupby("stage")[["P1", "P2", "P6"]].mean().round(3).rename(columns=lambda p: f"{p} ({', '.join(top_genes[p][:3])})"))"""),
                   ("md", "### Endocrine genes: where do the paper's progenitor markers sit?\nRank of each gene in each endocrine program (top-100 lists)."),
                   ("code", """G = ["Neurog3", "Btbd17", "Fev", "Pax4", "Chgb", "Neurod1", "Gcg", "Arx", "Peg10", "Ins1", "Gng12", "Sst", "Ghrl"]
display(pd.DataFrame({p: {g: (top_genes[p].index(g) + 1 if g in top_genes[p] else "") for g in G} for p in ["P7", "P8", "P10"]}).T)""")]

LIMITS = """### Caveats
- Labels: %s
- AUROC >= 0.9 = recovered, 0.75-0.9 = partial, < 0.75 = missed; a 'missed' label can still be covered by a mixture of programs.
- One k is shown (largest k with stability >= 0.8); lower k merges sub-states, higher k splits lineages further.
- Program names here (cell types, states) are interpretation for benchmarking against published labels."""


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def dataset_nb(ds):
    t = TEXT[ds]
    cells = [md(f"# {t['title']}\n\nStandard single-cell analysis vs consensus NMF on GPU (cnmfgpu), compared with the published findings."),
             md("## 1. Published / tutorial findings\n" + t["reference"] + "\n\n" + t["labels_note"]),
             code(SETUP % ds),
             md("## 2. Standard analysis\nTutorial pipeline (`compare_lib.standard_pipeline`): normalise 1e4, log1p, 2,000 HVG, scale, PCA 50, "
                "kNN 15 / 40 PCs, Leiden, UMAP; Wilcoxon markers per label."),
             code(STANDARD), code(DOTPLOT % (t["markers"],)), code(LEIDEN_MARKERS),
             md("## 3. cnmfgpu programs\nConsensus NMF (GPU, 30 restarts, 2,000 over-dispersed genes); k = largest k with stability >= 0.8."),
             code(KSEL), code(USAGE_UMAP),
             md("## 4. Comparison\nAUROC of each program's usage for each label; mean usage within labels; label table (best program, top-50 "
                "marker overlap with the standard Wilcoxon markers); ARI / NMI of the dominant program vs Leiden."),
             code(HEATMAP), code(LABEL_TABLE),
             md("## 5. Agreement, missed, novel\n" + t["agreement"] + "\n\n" + t["missed"] + "\n\n" + t["novel"])]
    for kind, s in EXTRA.get(ds, []):
        cells.append(md(s) if kind == "md" else code(s))
    cells.append(md(LIMITS % t["labels_note"]))
    return cells


def run(nb, path):
    nb.metadata["kernelspec"] = {"name": "cnmfgpu", "display_name": "cnmfgpu", "language": "python"}
    NotebookClient(nb, timeout=1800, kernel_name="cnmfgpu", resources={"metadata": {"path": OUT}}).execute()
    nbf.write(nb, path)
    print("wrote", path, flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    want = sys.argv[1:] or [d for d in ORDER if os.path.exists(os.path.join(HERE, "results", d, "compare", "summary.json"))]
    for i, ds in enumerate(ORDER):
        if ds not in want:
            continue
        nb = nbf.v4.new_notebook()
        nb.cells = dataset_nb(ds)
        if ds == "dilly":
            import dilly_cells
            nb.cells = nb.cells[:-1] + dilly_cells.cells(md, code) + nb.cells[-1:]
        run(nb, os.path.join(OUT, f"{i + 1:02d}_{ds}.ipynb"))
    if not sys.argv[1:] or "overview" in want:
        import overview_cells
        nb = nbf.v4.new_notebook()
        nb.cells = overview_cells.cells(md, code, ORDER, TEXT)
        run(nb, os.path.join(OUT, "00_overview.ipynb"))


if __name__ == "__main__":
    main()
