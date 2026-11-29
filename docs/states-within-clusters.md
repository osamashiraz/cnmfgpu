# Proposed use: cell states inside a cluster

**Proposal.** Use cnmfgpu as a routine step *after* clustering and annotation: for each cell type (or cluster) with enough cells,
fit consensus NMF on that cell type alone and look for programs that vary between its cells — stress, cycling, maturation,
activation, subtypes. Because the factorisation is batched, a scan over seven values of k takes 5–10 seconds per cell type on a
laptop GPU, so it can be run on every cluster of a dataset.

**The catch.** Inside one cell type the cells are similar, so the largest remaining sources of variation are often not states:
which donor or sample a cell came from, RNA from other cell types (ambient RNA, doublets, segmentation bleed), and sequencing
depth. NMF finds all of them, and all of them are perfectly "stable". The fit is therefore only half of the step; the other half
is `cg.state_checks`, and a program that passes it is a **candidate** state, not a finding.

## The routine

```python
import cnmfgpu as cg

# adata: raw counts of the whole dataset; obs["cell_type"] from your annotation; obs["donor"] = animal / donor / section
ct = "beta"
sub = adata[adata.obs.cell_type == ct].copy()

c = cg.ConsensusNMF("runs/states", ct)
ks = c.run(sub, ks=[2, 3, 4, 5, 6, 7, 8], n_restarts=30)          # seconds
ok = ks[(ks.stability >= 0.8) & (ks.k <= sub.n_obs / 100)]         # rule fixed in advance
prog = c.consensus(int(ok.k.max()))

checks = cg.state_checks(prog, adata, "cell_type", ct, sample_key="donor", out_dir=f"runs/states/{ct}_donors")
checks[checks["flags"] == ""]                                      # candidate states
```

`state_checks` returns one row per program:

| Column | Question | Flag |
|---|---|---|
| `cells_high` | How many cells use it (usage >= 0.25)? | `rare` if fewer than 20 cells or 1 % of the cell type |
| `r_log_counts` | Does usage follow the cell's total counts? | `depth` if \|r\| >= 0.3 |
| `other_group`, `other_group_frac` | Are its top-50 genes more than 2x higher in another cell type than in this one? | `other cell type: <name>` if at least half of them are |
| `top_sample`, `top_sample_share`, `top_sample_expected` | Do the high-usage cells come from one sample, beyond that sample's share of the cell type? | `one sample` if >= 80 % and >= 1.5x the expected share |
| `samples_found`, `samples_tested` | When each sample with >= 200 cells is fitted alone (k from 2 up to the chosen k), does the program come back (mutual best match, r >= 0.7)? | `not replicated` if found in fewer than 2 samples; `replication untested` if fewer than 2 samples could be fitted |

## Worked example: Baron human pancreas

Notebook: [`examples/02_states_within_cell_types.ipynb`](../examples/02_states_within_cell_types.ipynb); table:
`examples/states_baron_checks.csv`. Four donors, the authors' cell-type labels, five cell types with at least 500 cells.

| Cell type | Cells | Seconds for 7 values of k (GPU) | k chosen |
|---|---|---|---|
| beta | 2,525 | 10.0 | 8 |
| alpha | 2,326 | 7.0 | 8 |
| ductal | 1,077 | 5.7 | 8 |
| acinar | 958 | 5.1 | 8 |
| delta | 601 | 5.1 | 5 |

![Programs inside each cell type, by the first check they fail](img/states_baron.png)

**None of the 37 programs passes every check.** Counting each program once, by the first check it fails:

- **18 are made of another cell type's genes.** Acinar enzymes (*PRSS1, CTRB1, CELA3A*) inside alpha, beta and ductal cells — the
  usual ambient-RNA signature of pancreas — and T-cell, B-cell, mast-cell, endothelial and stellate genes carried by a handful of
  cells (doublets or misassigned cells). An endocrine program inside ductal cells (*CHGA, PCSK1N, SCG2*; 47 cells, found in 2 of
  3 donors) is replicated *and* flagged: replication does not rule out contamination, which is present in every donor.
- **3 are carried by one donor** (90 % or more of the high-usage cells): an NF-kB / stress program in beta cells from donor 3, a
  *NDRG1 / CDKN1C / MEG3* program in beta cells from donor 4, a cytoskeleton program in alpha cells from donor 3.
- **2 are rare** (6 cells each).
- **10 do not come back when donors are fitted alone.** This group contains the within-type structure the paper describes: a beta
  ER-stress program (*HERPUD1, DDIT3, TRIB3, HSPA5*; 264 cells, 60 % from donor 1, found in 1 of 4 donors) and the ductal split
  between an ion-transport program (*CFTR, SPP1, SERPINA5*; found in 1 of 3 donors) and a mucous program (*TFF1, TFF2*; 0 of 3).
  So known biology appears as programs but does not clear the replication check in this dataset.
- **4 could not be tested for replication**: acinar and delta cells have only one donor with at least 200 cells (88 % of acinar
  cells come from one donor).

A cycling program (*TOP2A, CENPF*) was found in alpha cells and comes back in 2 of 4 donors, but it rests on 6 cells and its
genes are higher in stellate cells, so it is flagged twice. It shows a limit of the contamination check: a real activity shared
with another cell type looks the same as contamination, and the genes have to be read.

**What this example shows.** The scan is cheap and it does surface the structure the paper reports. It also shows why the checks
are part of the method: taken at face value, "8 stable programs in beta cells" would have been read as eight beta-cell states,
when three are other cell types' RNA, two are single donors and none replicates across donors. With four donors of unequal size
this dataset cannot confirm a within-type state; it can only nominate candidates.

Two things were adjusted after the first run and are stated here for transparency: programs in cell types with a single usable
donor were at first left unflagged and are now marked `replication untested`; and the per-donor refit, at first done only at the
chosen k, now accepts a match at any k from 2 up to it (one donor supports fewer programs than four). The second change moved one
program in one donor; the stricter count is kept in `samples_found_same_k`.

## Worked example: malignant nuclei of KPC tumours

Data: Dilly et al. 2024 (GSE269313), single-nucleus RNA-seq of 17 KPC pancreatic tumour samples, untreated or treated with the
KRAS G12D inhibitor MRTX1133. The 58,039 nuclei that the authors labelled malignant were taken as the subset (their labels, not a
clustering done here). NMF was run inside each tumour (k 4 to 9) and each program summarised by its 50 top genes. Programs of
different tumours were grouped when their gene lists overlap (Jaccard >= 0.2, average linkage), and a group was kept when it has
programs from at least 3 tumours. The paper used the same design with scikit-learn NMF; this is not a like-for-like repeat.
Scripts: `benchmarks/run_dilly_malignant.py`, `benchmarks/dilly_vs_paper.py`, `benchmarks/dilly_chr5_region.py`,
`benchmarks/dilly_cnv_check.py`.

![Programs that recur across tumours, and the chr5 region per nucleus](img/dilly_tumour_programs.png)

The 17 fits gave 132 programs. They form 82 groups, 11 of which have programs from at least 3 tumours (50 programs); 60 groups
are a single program of one tumour.

- **The paper's six metaprograms.** All six come back. Genes shared between the two 50-gene lists (the paper's are in its
  Table S8): cell cycle 30, hypoxia 31, classical 31, mesenchymal 26, neural-like progenitor 27, partial EMT 23. The partial-EMT
  program also carries mitochondrial genes here, so nucleus quality may add to it. A seventh, adhesion program (*Itga2*,
  *Itgb6*, *Cd44*) shares 18 genes with the paper's mesenchymal list.
- **A block of neighbouring genes.** One group is a run of chr5 genes around *Cdk6*, *Abcb1a* and *Abcb1b* (16 to 27 of the 50
  top genes lie within 10 Mb; no other program has more than 13). It appears in three MRTX1133-resistant samples and in no other sample.
  The paper found amplification of this region in resistant tumours by exome sequencing and inferCNV.
- **Other cells or unresolved.** A macrophage-gene program is most likely other cells or doublets inside the malignant label
  (the paper also dropped an immune program). The collagen / matrix program is in nuclei that keep *Cdh1* but carry fibroblast
  genes (*Dcn*, *Pdgfra*, *Col1a1*, *Col3a1*) at about a tenth of the level in the fibroblasts of the same data, which fits
  doublets or fibroblast RNA at least as well as a tumour-cell state. A ribosomal program is unexplained. None was tested further.

**Checking the chr5 block without NMF.** For every malignant nucleus, the counts of all 40 expressed genes of the region were
divided by the nucleus' total counts and compared with the median over all malignant nuclei (lower panel of the figure):

| Resistant sample | Nuclei above 3x the median | NMF program | Paper (amplification) |
|---|---|---|---|
| KPC_3379 | 94 % (3,293) | yes | yes |
| KPC_3600 | 14 % (486) | yes | yes, a subclone of 13 % |
| KPC_3323 | 6 % (123) | no | no (*Yap1* only) |
| KPC_3421S | 1.5 % (31) | yes | no (*Myc* in the other lesion, KPC_3421L) |
| KPC_3421L, KPC_3441 | 0 to 0.1 % | no | no |
| the 11 other samples | 0 to 0.5 % | no | no |

In the flagged nuclei of KPC_3323 and KPC_3421S, 38 and 40 of the 40 genes are raised more than 2-fold, and the raised stretch
differs from that of KPC_3379 (where *Cdk14* to *Zfp804b* is not raised), so they are unlikely to be stray nuclei of that tumour.
NMF and the direct check each miss one: NMF finds the block in 31 nuclei of KPC_3421S but not in the 123 of KPC_3323.

**Checking with inferCNV.** inferCNV (infercnvpy, non-malignant nuclei as reference, 50-gene windows; 8 s for 68,479 nuclei)
was run on all nuclei, and the nuclei flagged above were compared with the rest of their tumour
(`benchmarks/dilly_cnv_check.py infercnv`):

| Sample | inferCNV value at the region, flagged / other nuclei | Flagged nuclei whose profile elsewhere in the genome is closest to their own tumour (other nuclei) |
|---|---|---|
| KPC_3379 | 0.72 / 0.23 | 90 % (82 %) |
| KPC_3600 | 0.45 / 0.09 | 65 % (82 %) |
| KPC_3323 | 0.28 / 0.12 | 92 % (89 %) |
| KPC_3421S | 0.57 / 0.03 | 45 % (87 %) |

Reference cells are at 0.01 (sd 0.04). inferCNV sees the gain in the flagged nuclei of all four samples. In KPC_3323 it is
weaker than in the others and the flagged nuclei are clearly that tumour's own. In KPC_3421S the gain is strong, but only 14 of
the 31 nuclei look like the rest of that sample elsewhere in the genome, so their origin is not settled. inferCNV uses the same
expression data, and the authors' malignant label was itself made partly from inferCNV, so this is a second method, not
independent evidence; DNA from these tumours would be.

The same idea as a function: `cg.gene_blocks` flags programs whose top genes are neighbours on a chromosome, and
`cg.region_scores` does the per-cell check. On the 132 per-tumour programs `gene_blocks` flags eleven. With the checks of
`private_checks` (depth-aware, on held-out genes), two pass: the chr5 programs of KPC_3379 and KPC_3600. The chr5 program of
KPC_3421S, the *Yap1* program of KPC_3323 and the others fail. A flag is a prompt to look, not a call.

The grouping, its null and the checks on private programs are now functions of the package; the same data run through them,
with pass and fail for every private program, is on [shared and private programs](shared-and-private.md).

What this does and does not show:

- NMF inside the tumour subset recovers known states and the expression footprint of a reported amplification, without being
  given gene lists or treatment labels. The genes are known ones, not new biomarkers.
- The direct check gives 14 % for KPC_3600, where the paper's inferCNV gives 13 %. Raised chr5 expression in a few nuclei of
  KPC_3323 and KPC_3421S, which the paper does not report, is not confirmed: KPC_3323 has no NMF program for it, the KPC_3421S
  program fails the checks, both methods read the same expression data, and no DNA was analysed.
- Counts are samples, not animals: KPC_3421L and KPC_3421S are two lesions of one mouse (the paper's Table S7), so the resistant
  group is 5 mice. The pattern was noticed after looking at the results, the 3x threshold was chosen then too, and resistant
  tumours were collected much later than vehicle tumours. It is a description, not a test of resistance.
- Recurrence is not chance overlap of gene lists. When gene names are shuffled inside each tumour among genes of similar
  expression (500 shuffles, `cg.recurrence`, `benchmarks/dilly_shared_private.py`), no group recurs in any shuffle, and the largest overlap between
  programs of different tumours is a Jaccard of 0.10, against the cut-off of 0.2 and 142 pairs above it in the data. This does
  not show that a recurring program is biology: quality and other-cell programs recur too.
- The grouping sits near its threshold: the three block programs share a quarter of their genes (Jaccard 0.25 to 0.27). At a
  cut-off of 0.25 nine groups recur and the block is still one of them; at 0.3 seven recur and the block is no longer grouped.
- Other single-tumour programs are sex genes, heat shock, acinar RNA or immune cells.
- The treatment comparisons did not hold up in this re-analysis (see [benchmarks](benchmarks.md)).

## Requirements and safeguards

Collected from four independent reviews of this proposal (single-cell, spatial, cancer and developmental biology).

**Before fitting**
- Start from raw counts after cell QC. Flag ambient RNA and doublets first (for example SoupX / DecontX, scDblFinder); flagged
  cells need not be removed, but their flags should be compared with program usage.
- Cells: at least about 500 in the cell type, and about 100 times as many cells as programs. Below about 200 cells the result is
  exploratory.
- Replicates: at least 3 donors / animals, each with enough cells of that type (about 200) to be fitted alone. Report cells per
  donor per cell type.
- Genes: cNMF's over-dispersed genes chosen inside a homogeneous cell type pick up ambient and contaminant genes. Consider fixing
  the gene list from the whole dataset (`genes=`) and compare.

**Choosing k**
- Keep k small (2 to about 8, and no more than cells / 100). Stability near 1 at k = 2–3 is the rule, not a sign of two or three
  states: a split by donor or depth is perfectly stable. Refit the chosen k with other seeds.

**Reading the programs**
- Run `state_checks` and read the genes of every flagged program; flags are prompts, not verdicts.
- Sex genes (*XIST*, *UTY*), mitochondrial, ribosomal and heat-shock / immediate-early genes (*HSPA1A*, *JUN*, *FOS*) usually mark
  sample, quality or dissociation effects.
- In tumours, pooled NMF on malignant cells mostly finds tumour identity and copy number: in the Dilly benchmark 15 of 20 pooled
  programs take at least 30 % of their usage from one tumour, and two match known amplifications. Runs of neighbouring genes on
  one chromosome point to copy number. For shared states use per-tumour fits and keep programs that recur across at least three
  animals (metaprograms).
- In differentiating tissue a program inside one cluster is a slice of a continuum. Usage along a gradient is not time, lineage or
  fate; use a trajectory method when the question is order or branching, and one sample per stage cannot separate stage from sample.
- In spatial data, compare usage with the composition of the neighbourhood (fraction of each other cell type within 15–30 µm) and
  with cell area and counts: a "state" seen only next to one neighbouring cell type is usually segmentation bleed. Do not apply
  this to clusters of Visium spots, which are mixtures; a within-cluster program there tracks composition.

**Before calling it a state**
- Present in at least 2, preferably 3 or more, donors at similar usage, and found again in an independent dataset.
- An orthogonal marker (protein, in situ) for any state that gets a name.
- Condition effects: average usage per donor / animal and test donors, never cells. Program usage is derived from the same
  expression values, so differential expression between high- and low-usage cells is description, not a test.
- Wording: "cells with high usage of program X", not "subtype X".

## Limits of the checks

- The per-sample refit needs samples with enough cells and uses a correlation cut-off (r >= 0.7); a real program in small samples
  can fail it.
- The other-cell-type check compares with the cell types in your own annotation, so it cannot see contamination from a cell type
  that was not annotated, and it also flags real activities shared with another cell type (cycling).
- Thresholds (0.25 usage, 80 % from one sample, 2x higher in another type) are defaults chosen for this example, not calibrated
  on other tissues.
