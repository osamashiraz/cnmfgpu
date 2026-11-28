"""Cells of notebooks/00_overview.ipynb (used by build_compare_notebooks.py)."""

INTRO = """# cnmfgpu vs standard analysis — overview of six public datasets

Each dataset was analysed twice: (1) the **standard tutorial pipeline** (normalise, HVG, PCA, kNN, Leiden, UMAP, Wilcoxon markers) and
(2) **cnmfgpu** (consensus NMF on GPU, 30 restarts, k = largest k with stability >= 0.8). Programs were then compared with the published
labels and findings. Per-dataset notebooks (01–06) hold the figures and the detailed Agreement / Missed / Novel text.

| # | Dataset | Tissue | Reference |
|---|---|---|---|
| 01 | PBMC 3k (10x) | human blood | Seurat / scanpy tutorials |
| 02 | paul15 | mouse myeloid progenitors | Paul et al. 2015, *Cell* |
| 03 | Visium lymph node (10x) | human lymph node, spots | scanpy spatial tutorial; Kleshchevnikov et al. 2022 (cell2location) |
| 04 | Baron human pancreas (GSE84133) | human islets, 4 donors | Baron et al. 2016, *Cell Systems* |
| 05 | Byrnes developing pancreas (GSE101099) | mouse E12.5–E17.5 | Byrnes et al. 2018, *Nat Commun* |
| 06 | Dilly KPC + MRTX1133 (GSE269313) | mouse PDAC snRNA-seq, 17 tumours | Dilly et al. 2024, *Cancer Discov* |"""

TABLE = """import json, os, sys
import pandas as pd, matplotlib.pyplot as plt, numpy as np
from IPython.display import display
plt.rcParams.update({"font.family": "Arial", "font.size": 10})
HERE = os.path.abspath("..")
DS = %r
rows = []
for d in DS:
    f = os.path.join(HERE, "results", d, "compare", "summary.json")
    if os.path.exists(f):
        s = json.load(open(f)); s["dataset"] = d; rows.append(s)
S = pd.DataFrame(rows).set_index("dataset")
cols = ["cells", "label_source", "labels", "k", "recovered", "partial", "missed", "programs_cell_type", "programs_sub_state",
        "programs_shared", "ARI_dominant_program", "ARI_leiden", "leiden_clusters", "cnmfgpu_minutes_k_scan"]
display(S[[c for c in cols if c in S]])"""

FIG = """fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
S[["recovered", "partial", "missed"]].plot.barh(stacked=True, ax=ax[0], color=["#2b7a3d", "#e0a526", "#b3352d"])
ax[0].set_xlabel("# reference labels"); ax[0].set_title("Labels recovered by a program (AUROC)"); ax[0].invert_yaxis()
x = np.arange(len(S)); w = 0.38
ax[1].barh(x - w / 2, S.ARI_leiden, w, label="Standard (Leiden)", color="grey")
ax[1].barh(x + w / 2, S.ARI_dominant_program, w, label="cnmfgpu (dominant program)", color="k")
ax[1].set_yticks(x, S.index); ax[1].invert_yaxis(); ax[1].set_xlabel("ARI vs reference labels"); ax[1].legend(fontsize=8)
ax[1].set_title("Agreement of hard assignments with labels")
plt.tight_layout(); plt.show()"""

ARI_NOTE = """**Reading the two panels.** 'Recovered' means some program separates the label's cells with AUROC >= 0.9; several labels can
share one program, and the best program is picked after the fact, so the bars are an upper bound. For the Visium lymph node and the
Byrnes data no labels were deposited, so labels are annotated Leiden clusters from the same standard pipeline — Leiden agrees with them
by construction there. ARI only scores the single dominant program per cell and depends on the number of clusters (NMI is in each
notebook)."""

SYNTH = """## What the comparison shows across datasets

**Agreement (what cnmfgpu reproduces).**
- The large populations found by the tutorials / papers have a program with matching marker genes in all six datasets (typically
  20–45 of the top 50 genes are also standard Wilcoxon markers).
- Agreement with labels is similar to Leiden's: ARI is higher for the dominant program on PBMC, paul15 and Baron (+0.08 to +0.20),
  NMI is within 0.03 either way. Several label sets are themselves clusters of the same data (PBMC tutorial, paul15, and the
  annotated Leiden clusters of the lymph node and Byrnes), so this is consistency, not accuracy.
- Substructure that the papers describe appears as programs: the ductal *CFTR* vs *KRT19* split (Baron), three ordered erythroid
  programs (paul15), hypoxia and cycling metaprograms (Dilly).

**Missed (where the standard analysis or the paper sees more).**
- Populations of tens of cells get no program at the chosen k: gamma / epsilon / Schwann (Baron), delta / epsilon (Byrnes).
- States defined by a few genes on a continuum: the Fev-high endocrine progenitor (Byrnes), naive vs memory CD4 T (Seurat).
- The paper's treatment shifts in KPC tumours (3 days of MRTX1133; pEMT at resistance) are not reproduced — nor by scoring the
  paper's genes — with 3 vs 3 tumours and a sex imbalance.

**What limits the reading of 'new' programs.**
- **Replication**: in random halves of the cells or spots only 4 of 10 (PBMC), 6 of 12 (paul15) and 5 of 16 (lymph node) programs
  are found again. Programs carried by few cells (pDC / plasma, cycling, FDC, small fetal immune programs) are candidates.
- **Donor / sample / tumour effects**: several Baron programs are carried by one donor; Byrnes stage trends rest on one sample per
  stage; 15 of 20 pooled malignant programs in Dilly take >= 30 % of their usage from one tumour, two of them matching known
  amplifications. NMF finds these but cannot tell biology from sample.
- **Technical programs**: ribosomal / depth (PBMC P1), mitochondrial (lymph node P9, Dilly P18), heat-shock / AP-1 (Dilly P20),
  sex genes, and other cell types' RNA inside a class (immune, CAF and endothelial programs in Dilly 'malignant' nuclei).
- **Marker-scored labels can be wrong**: the lymph-node 'smooth muscle' cluster matches the mitochondrial program; the Byrnes
  'Fev-high' cluster mixes progenitor-like and alpha cells.

**Practical reading.** Use clustering for the coarse partition and cnmfgpu for (i) activity programs, (ii) mixtures and gradients, and
(iii) a candidate list of sub-states — each to be checked across donors / animals, against other cell types' genes and against depth
before it is interpreted (`cnmfgpu.state_checks`, `cnmfgpu.replicate`)."""


def cells(md, code, order, text):
    out = [md(INTRO), code(TABLE % (order,)), code(FIG), md(ARI_NOTE), md(SYNTH), md("## Per-dataset summary")]
    for i, d in enumerate(order):
        t = text[d]
        if not t.get("agreement"):
            continue
        out.append(md(f"### {i + 1:02d}. {t['title']}\n" + t["agreement"] + "\n\n" + t["missed"] + "\n\n" + t["novel"]))
    return out
