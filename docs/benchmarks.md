# Benchmarks

All numbers on this page come from tables in `benchmarks/results/`; scripts and rerun instructions are in
[`benchmarks/README.md`](../benchmarks/README.md). One machine: Apple M3 Pro (12 cores, GPU through MPS).

## 1. Speed

Factorisation of one k with 30 restarts, same prepared input for each engine (`benchmarks/run_speed.py` → `results/speed.csv`).

![Seconds for 30 restarts by engine](img/speed.png)

| Data (cells x genes factorised, k) | cNMF, 1 process | cNMF, 8 processes | cnmfgpu on the CPU | cnmfgpu on the GPU | GPU vs 1 process | GPU vs 8 processes |
|---|---|---|---|---|---|---|
| PBMC 3k (2,638 x 2,000, k = 10) | 45 s | 14 s | 1.8 s | 1.8 s | 25x | 8x |
| paul15 (2,730 x 2,000, k = 12) | 87 s | 23 s | 3.8 s | 2.0 s | 43x | 11x |
| Visium lymph node (4,035 x 2,000, k = 16) | 514 s | 106 s | 12 s | 6.6 s | 78x | 16x |
| Xenium tissue crop s1 (145,582 x 4,711, k = 16) | not timed | 15.0 min | not timed | 2.6 min | | 6x |
| Xenium mouse brain, public (63,013 x 5,006, k = 30) | not timed | 21.0 min | not timed | 2.1 min | | 10x |

The GPU engine is 25–78x faster than original cNMF on one process and 8–16x faster than cNMF spread over 8 processes. Most of the gain is the batching, not the GPU: the same engine on the CPU is already 23–41x faster than one-process cNMF, and on data this small the GPU adds a factor of 1–2 (it matters more as cells x genes grows). Timings are single runs, rounded to 0.06 s.

The last two rows are tissue sections (`benchmarks/run_speed_tissue.py` → `results/speed_tissue.csv`, `results/speed_mouse_brain.csv`): the pancreas crop of the [third example](examples.md) and the public 10x mouse brain section of the fourth. 30 restarts take 15.0 min (crop, k = 16) and 21.0 min (mouse brain, k = 30) with cNMF on 8 processes, and 2.6 and 2.1 min on the GPU: 6x and 10x. One-process cNMF and the CPU engine were not timed on these.

What is and is not timed: reading the prepared matrix, all restarts, and writing the spectra files. Gene selection, combining and
the consensus are the same cNMF code for every engine and are not included; for a whole k scan they add a fixed cost, so
end-to-end gains are smaller (22–34x against one-process cNMF in the first benchmark run, `results/summary.csv`). Each engine uses
its own default stopping rule (PyTorch: relative fall of the objective < 1e-6 over 10 iterations; cNMF: scikit-learn's 1e-4), and
these are not the same quantity. Timings are single runs.

**NVIDIA GPU.** One check on Google Colab (Tesla T4; `benchmarks/colab_cuda_test.ipynb` → `results/colab_cuda_results.csv`), PBMC 3k,
2,000 genes, k = 10, 30 restarts: 90 s with cNMF on 2 processes, 11 s with the PyTorch engine on the CPU, 1.9 s on the T4 (47x
against cNMF on Colab's 2 cores). The GPU programs match cNMF in 10 of 10, all at r >= 0.99. Tissue-sized data was not run on CUDA.

## 2. Do the engines give the same programs?

![r of gene scores between engines, per program](img/engine_agreement.png)

| Dataset | k | Programs with a mutual best match | r of matched programs |
|---|---|---|---|
| paul15 | 12 | 12 of 12 | >= 0.9999 |
| Visium lymph node | 16 | 16 of 16 | >= 0.95 (median 0.9995) |
| PBMC 3k | 10 | 9 of 10 | 8 at >= 0.99, one at 0.84; one program differs (r 0.11) |
| Xenium tissue crop s1, GPU fit of the example | 16 | 16 of 16 | >= 0.999 |
| Xenium tissue crop s1, second GPU fit (other random starts) | 16 | 15 of 16 | 13 at >= 0.99, 0.91, 0.83; one program differs (r 0.49) |
| Xenium mouse brain (public), GPU fit of the example | 30 | 30 of 30 | 29 at >= 0.99, lowest 0.986 |
| Xenium mouse brain (public), second GPU fit | 30 | 29 of 30 | 26 at >= 0.99, three at 0.95 to 0.98; one program differs (r 0.45) |

PBMC 3k at k = 10 is at the edge of the stability rule, and one program depends on the random restarts in both engines (GPU at
seed 14: separate FCGR3A monocytes; cNMF at seed 14: a broad monocyte program and a program without recognisable biology). It is
not a tolerance effect (cNMF at 1e-6 gives the same). Over 11 seeds each, both engines separate 6.8 of 8 labels on average, ARI
vs labels is 0.706 (GPU) and 0.710 (cNMF), and the FCGR3A program appears in 7 of 11 (GPU) and 9 of 11 (cNMF) runs — not
distinguishable with 11 seeds (`results/pbmc3k/seed_variability_k10.json`). The practical point: a k near the stability cut-off
needs more than one seed, with either engine.

The tissue crop shows the same thing on spatial data (`results/agreement_tissue_kscan.csv`, `results/agreement_tissue_k16.csv`). The
GPU fit of the example gives the same 16 programs as cNMF. A second GPU fit with other random starts differs in one program (two
acinar programs and a *Marco / Tnc* program where cNMF and the first GPU fit have three acinar programs), and the two GPU fits
differ from each other in the same way (15 of 16 mutual, 13 at r >= 0.99). Stability at k = 16 is 0.83, close to the cut-off.
cNMF was run once on the crop, so its own variation between random starts was not measured there. The public mouse brain section
behaves the same way (`results/agreement_mouse_brain_kscan.csv`, `results/agreement_mouse_brain_k30.csv`): one GPU fit reproduces
all 30 cNMF programs, a second differs in one, at a stability of 0.83.

## 3. Standard analysis vs cnmfgpu vs the studies

Each dataset was analysed twice — the tutorial pipeline (normalise, 2,000 HVG, PCA, kNN, Leiden, UMAP, Wilcoxon markers) and
cnmfgpu (30 GPU restarts per k, k = largest k with stability >= 0.8) — and both were compared with the reference labels and with
what the study reports. Notebooks: [`benchmarks/notebooks/00_overview.ipynb`](../benchmarks/notebooks/00_overview.ipynb) and
`01`–`06`.

![Labels separated by a program; ARI and NMI against the labels](img/labels.png)

| Dataset | Reference labels | k | Labels separated / partial / missed | ARI: program vs Leiden | NMI: program vs Leiden | Programs found again in random halves |
|---|---|---|---|---|---|---|
| PBMC 3k | tutorial clusters, 8 | 10 | 7 / 1 / 0 | 0.71 vs 0.63 | 0.77 vs 0.79 | 4 of 10 |
| paul15 | paper's clusters as lineages, 9 | 12 | 7 / 2 / 0 | 0.45 vs 0.33 | 0.59 vs 0.57 | 6 of 12 |
| Visium lymph node | named Leiden clusters, 9 * | 16 | 7 / 1 / 1 | 0.33 vs 0.96 * | 0.47 vs 0.98 * | 5 of 16 |
| Baron human pancreas (GSE84133) | authors, 13 | 18 | 12 / 1 / 0 (9 with their own program) | 0.66 vs 0.46 | 0.79 vs 0.76 | not run |
| Byrnes developing pancreas (GSE101099) | named Leiden clusters, 12 + an unassigned bin * | 24 | 10 / 2 / 0 (bin: partial) | 0.40 vs 0.44 * | 0.67 vs 0.78 * | not run |
| Dilly KPC + MRTX1133 (GSE269313), all nuclei | authors, 5 | 10 | 4 / 1 / 0 | 0.17 vs 0.05 | 0.46 vs 0.34 | not run |

\* No deposited labels: the reference is the standard pipeline's own Leiden clustering named with marker genes, so Leiden matches it
by construction.

**How to read the table.** "Separated" means that some program's usage separates the label's cells with AUROC >= 0.9. The best
program is chosen after the fact and several labels can share one, so it is an upper bound: in Baron, delta, gamma and epsilon
cells are all separated by the delta program, and 13 Schwann cells by a myeloid program. Except for Baron and Dilly, the labels
are themselves clusterings of the same cells, so agreement is consistency, not accuracy. ARI is higher for the dominant program
on PBMC, paul15 and Baron; NMI is within 0.03 either way; ARI also depends on the number of clusters (Leiden gave 23 clusters for
Baron's 13 labels).

### Replication in random halves

![Half-vs-half correlation per program](img/split_halves.png)

Each dataset was split five times into random halves of its cells or spots; a program counts when the two halves' matching
programs are each other's best match with r >= 0.7 in at least 4 of 5 splits. The programs that pass are the large ones. Rare
populations (15 platelets, 37 dendritic cells) cannot pass by construction, and the cut-off is sharp (the PBMC B-cell program
sits at r 0.69–0.70, the lymph-node interferon program at 0.68). For the lymph node the halves are neighbouring spots of one
section, which is not independent replication.

### Dataset by dataset

**PBMC 3k** (scanpy / Seurat tutorial)
- *Agreement*: programs for CD14 and FCGR3A monocytes, B, NK / cytotoxic, dendritic cells and platelets, with 16–44 of the top-50
  genes shared with the tutorial's Wilcoxon markers. CD4 T cells are separated by a ribosomal-protein program (mean usage 0.49
  over all cells; *CD3D* rank 26), a translation / background axis and not a T-cell identity program.
- *Missed*: CD8 T cells (AUROC 0.898; they use the ribosomal plus the cytotoxic program); naive vs memory CD4.
- *Candidates from NMF*: a pDC / plasma-cell program (*LILRA4, CLEC4C, IGJ, MZB1*) and a cell-cycle program. Neither is found
  again in random halves.

**paul15** (Paul et al. 2015, mouse myeloid progenitors)
- *Agreement*: erythroid, MEP (*Gata2, Apoe*), GMP, neutrophil, megakaryocyte, DC and lymphoid programs. Erythroid cells use three
  overlapping programs in order (*Gata2 / Apoe*, then *Car1*, then *Hba-a2*), consistent with the paper's erythroid gradient; the
  order follows clusters derived from the same data and is not time.
- *Missed / weaker*: monocytes are partial (0.897). The "Baso" label is partial (0.82), but in scanpy's copy of the data its 369
  cells are largely monocyte-like, so this says as much about the label as about NMF.
- *Further structure*: cycling, ribosomal and ER / secretory programs.

**Visium human lymph node** (one section)
- *Consistent with the named regions*: B follicles, T zone, proliferation in follicle centres, plasma cells, a medullary sinus
  program (macrophage plus sinus-endothelium genes), vascular endothelium with HEV markers.
- *Replicated in halves*: only B, T, proliferation, plasma and a mitochondrial-gene program.
- *Candidates*: an FDC / light-zone program (*CR2, FDCSP, CLU*) and an interferon-stimulated-gene program (*ISG15, IFIT1, MX1*;
  Moran's I 0.89). cell2location reports an interferon B-cell region in this tissue; the correspondence was not tested.
- *Marker-scored cluster names that are wrong*: the "smooth muscle" cluster is best matched by the mitochondrial-gene program,
  and the "fibroblasts / capsule" cluster by an inflamed-stroma program (*CCL20, CXCL5*), not by the collagen program.
- Usage is spatially smooth (median Moran's I 0.53). That describes the pattern; it does not validate the programs, and usage is
  not a cell-type proportion.

**Baron human pancreas** (4 donors)
- *Agreement*: 9 populations have a program of their own (beta, alpha, delta, acinar, endothelial, quiescent and activated
  stellate, macrophage, mast). Ductal cells split into a *CFTR* ion-transport program and a *KRT19* program, as in the paper's
  ductal continuum.
- *Missed*: gamma (255 cells), epsilon (18) and Schwann (13) cells have no program; no beta ER-stress program at this k.
- *Donor effects*: alpha cells are split between two programs by donor (*PDK4 / MUC13* program: mean usage 0.59 and 0.47 in donors
  3 and 1, 0.05 in donor 2); a *DLK1 / MEG3* beta program is 0.57 in donor 4 and 0.10–0.21 elsewhere; the cytokine stellate
  program (*IL6, IL11, CSF3*), which resembles the paper's immune-activated stellate state, is 0.56 in donor 3 and 0.03 in donor 2.

**Byrnes developing mouse pancreas** (one sample at E12.5 and E17.5, two at E14.5)
- *Agreement*: acinar, ductal / trunk, Ngn3+ progenitors (*Neurog3* rank 1, *Btbd17* rank 2, *Pax4* rank 4), beta, mesothelium,
  mesenchyme, endothelium, erythroid, neural crest.
- *Missed*: the paper's Fev-high endocrine progenitor is not a program (*Fev* is rank 68 of the Ngn3 program). The marker-scored
  "Fev-high" cluster mixes progenitor-like and alpha cells, so its separation by a program is not recovery of that state.
- *Stage*: within mesenchyme, an early program falls from 0.65–0.72 (E12, both E14 samples) to 0.26 (E17) and a fibroblast
  program rises from 0.04–0.16 to 0.60. E17 is one sample, so stage cannot be separated from sample.
- *Further structure*: ten small programs with the genes of fetal haematopoietic cell types (expected biology); several rest on
  fewer than 25 cells and most of their usage comes from the E17 sample.

**Dilly KPC tumours treated with MRTX1133** (snRNA-seq; 17 samples from 16 mice)

![Malignant programs per tumour sample](img/dilly_per_tumour.png)

- *All nuclei*: CAF, endothelial, TAM and pericyte programs (AUROC 1.0); malignant nuclei split by tumour in both methods.
- *Malignant nuclei, agreement with the paper*: a hypoxia program and a cycling metaprogram (per-sample NMF, 9 samples). Two
  programs are made of neighbouring genes that match amplifications the paper found by exome sequencing and inferCNV —
  *Cdk6 / Abcb1a / Abcb1b* (chr5; 74 % of usage from resistant KPC_3379) and *Yap1 / Birc2 / Birc3* (chr9; resistant KPC_3323
  only). No copy-number analysis was done here: the amplification is the paper's finding, the expression program only matches it.
- *Per-tumour fits, against the paper's gene lists (Table S8)*: all six metaprograms come back, with 23 to 31 of 50 genes
  shared (`results/dilly/malignant/metaprograms_vs_paper.csv`).
- *Per-tumour fits*: the *Cdk6 / Abcb1a / Abcb1b* block is a program of its own in three resistant samples (KPC_3379, KPC_3421S,
  KPC_3600) and in no other sample; the pooled fit shows it only in KPC_3379. A per-nucleus check without NMF finds the region
  raised in 94 %, 1.5 % and 14 % of their nuclei, and in 6 % of KPC_3323, which NMF missed. Figure and limits in
  [states inside a cluster](states-within-clusters.md#worked-example-malignant-nuclei-of-kpc-tumours).
- *Not reproduced*: the shift at 3 days of treatment (the group means move as published, but each is carried by one tumour, no
  test passes FDR with 3 vs 3, and the groups differ by sex); partial EMT as one program of the pooled fit (the per-tumour fits do give it; the paper's state shares come from a
  different method, so this is not a like-for-like test). Scoring the paper's state genes per tumour gives no significant effect
  either (p 0.15–0.84).
- *Exploratory*: two programs are lower in resistant than in vehicle tumours (*Egfr / Itga2 / Hmgcs1* and *Sox6 / Rora / Nr5a2*;
  q < 0.1), but vehicle tumours were collected after days to weeks and resistant tumours after 42–224 days, so treatment is
  confounded with tumour age.
- *What the figure shows*: 15 of the 20 pooled programs take at least 30 % of their usage from one tumour sample. Pooled NMF on
  malignant cells mostly finds tumour identity; shared states need per-tumour NMF and metaprograms, as the paper did.
- *Contamination*: immune, CAF-like and endothelial-like programs inside the authors' "malignant" class.

## 4. What the benchmarks support

- The GPU engine gives the same programs as original cNMF where programs are stable, and is much faster.
- The large annotated populations get a matching program in every dataset; populations of tens of cells and few-gene states do not.
- Additional programs — activities, rare populations, sub-states — are candidates. In these data most of them are either not
  replicated or carried by one donor, sample or tumour; technical programs (ribosomal / depth, mitochondrial, heat-shock, sex
  genes) and other cell types' RNA also appear as programs.
- Clustering and NMF are complementary: clustering for the coarse partition, NMF for activity programs, mixtures and gradients,
  and for a list of candidate sub-states to check ([States inside a cluster](states-within-clusters.md)).
