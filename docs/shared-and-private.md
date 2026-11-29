# Shared and private programs

cNMF finds programs. In a study with several samples, the next question is which of them are shared and which belong to one
sample. This page describes the three functions cnmfgpu adds for that, and what they give on a public cancer dataset.

## Why

In disease, programs come in two kinds.

- **Shared** programs return in many patients or animals: cell cycle, hypoxia, a lineage state, a response to treatment. They
  are what a study usually wants to report.
- **Private** programs belong to one tumour or one tissue. Some are biology: a clone with its own genomic change. Many are not:
  sex genes, a quality axis, RNA from other cells in that library.

For tumour cells, a fit on all samples pooled mixes the two and mostly returns tumour identity (in the KPC tumours below, 15 of 20 pooled programs
take at least 30 % of their usage from one tumour). The two kinds also need different evidence. A shared program is supported by
coming back in other samples. A private one has no other sample to come back in, so it must be shown to be stable inside its
sample and absent from the others.

## The steps

```python
import numpy as np
import pandas as pd
import cnmfgpu as cg

# tumour: raw counts of the cells of interest from all samples; obs["sample"] names the sample
fits = cg.fit_per_sample(tumour, "sample", "runs/per_sample", ks=[4, 5, 6, 7, 8, 9])

means = pd.Series(np.asarray(tumour.X.mean(0)).ravel(), index=tumour.var_names)
rec = cg.recurrence(fits, min_samples=3, jaccard=0.2, gene_means=means,
                    individual={"T1a": "P1", "T1b": "P1"})     # two lesions of one patient count once
rec.groups      # shared programs: samples they are in, most frequent genes
rec.null        # the same rule after shuffling gene names
rec.programs    # every program with its status: shared, partial or private

pos = cg.read_gene_positions("genes.gtf.gz")   # the GTF of your reference (e.g. Cell Ranger's genes/genes.gtf.gz), or a table
                                                # with gene, chromosome, start (mouse: benchmarks/data/download_gene_positions.sh)
checks = cg.private_checks(fits["T2"], tumour, "sample", "T2", "runs/checks", gene_pos=pos,
                           gene_classes={"immune RNA": r"^(Ptprc|Cd52|Coro1a|Lcp1)$"})
checks[checks.robust]
```

| Step | Question | What makes it robust |
|---|---|---|
| `fit_per_sample` | What are the programs of each sample? | k per sample by the stability rule; samples with too few cells are skipped |
| `recurrence` | Which programs are shared? | Top-50 gene lists must overlap (average Jaccard >= 0.2) across at least 3 samples, or 3 individuals when several samples come from one patient or animal (`individual=`). The rule is re-run after shuffling gene names inside each sample, among the genes its fit used and within bins of similar expression, to show the overlap is not chance |
| `private_checks` | Is a private program reproducible? | It must return in refits with other random starts (2 of 3, one-to-one match) and be matched (r >= 0.7) in both halves of at least half of the random splits of the sample's cells, be used by at least 50 cells, not follow sequencing depth, and not be sex, mitochondrial, ribosomal, heat-shock or haemoglobin genes. Marker genes of the tissue's other cell types can be added (`gene_classes`) so that their RNA is flagged |
| `gene_blocks`, `region_scores` (run inside `private_checks`) | Is it a genomic change? | The top genes must be neighbours on a chromosome, more than in any random gene set. Then, without NMF, every cell is scored for the whole region (a cell counts when the region's share of its counts is above 3x the median and it has at least 10 counts there, so shallow cells are not picked by chance). The region must be raised in at least 50 cells of this sample and in no unrelated sample; at least 80 % of its genes must be raised against their expected counts at the same depth, tested on held-out genes (cells are picked with half of the region's genes and the other half is measured in them); and the cells must look like this sample elsewhere in the genome |

Each program gets a verdict: **pass**, **borderline** (one cut-off missed narrowly, or a region with fewer than 20 expressed genes,
too short for a reliable per-cell call) or **fail**. All cut-offs are arguments of `private_checks`; fix them before looking.

A program that passes is a **candidate**. Everything here reads expression; a genomic change needs a copy-number method or DNA
to confirm it.

## What cnmfgpu adds

Fitting NMF per tumour and grouping the programs into shared "metaprograms" is established in cancer single-cell studies
(Tirosh et al. 2016; Puram et al. 2017; Neftel et al. 2019; Kinker et al. 2020; Barkley et al. 2022; Gavish et al. 2023, which
also requires programs to be robust inside each tumour), and tumour-specific programs that follow copy number are long known.
cNMF does not include this workflow. cnmfgpu packages it, adds a permutation null for the grouping, an audit of the programs
that are left over, and a link from a private program to a genomic region with a cell-by-cell test. To our knowledge no
existing tool does all of these; the individual ideas are not new. The speed of the GPU engine is what makes this practical: `private_checks` refits each
sample seven times.

## Worked example: KPC pancreatic tumours

Data: Dilly et al. 2024 (GSE269313), 58,039 malignant nuclei from 17 tumour samples of 16 mice (two lesions of one mouse are
counted as one individual), untreated or treated with the KRAS G12D inhibitor MRTX1133. The malignant label is the authors',
made partly from inferCNV. Script: `benchmarks/dilly_shared_private.py`.

**Shared.** The 17 fits give 132 programs: 50 shared, 20 partial (two individuals) and 62 private. The 50 shared ones form 11
groups. After shuffling (500 times) no group is shared, and the largest overlap between samples is a Jaccard of 0.09 (the data
has 139 pairs above 0.2). Six groups match the paper's six metaprograms (cell cycle, hypoxia, classical, mesenchymal,
neural-like progenitor, partial EMT; 23 to 31 of 50 genes in common with its lists); the partial-EMT match rests largely on
mitochondrial genes, *S100a6*, *Krt8* and *Clu*. About half of the 11 groups are not tumour-cell states: immune RNA, collagen RNA,
ribosomal genes, and the chr5 gene block below. See [states inside a cluster](states-within-clusters.md#worked-example-malignant-nuclei-of-kpc-tumours).

**Private.** Of the 82 partial and private programs, 32 pass, 4 are borderline and 46 fail. The most common reasons to fail:
not found in halves of the cells (33), used by fewer than 50 cells (29), region not raised as a whole (6), ribosomal genes (4),
depth (3), immune or acinar RNA (3, flagged with marker genes of those cells), sex genes (2). The ones that pass are mostly a
tumour's own version of a shared state that fell below the overlap cut-off: a classical-like program with *Prom1* and *Mecom*,
a mesenchymal one with *Fn1*, *Vegfa* and *Hmga2*, a gastric-like one with *Anxa10* and *Pparg*. Passing means reproducible
inside the tumour, not malignant: one immune program still passes because few of its top genes are on the marker list.

How strict the halves test should be was tested here. Requiring a one-to-one match in both halves of every split failed 46
programs, 45 of which came back in all three refits with other random starts; with half the cells a program often merges with a
neighbour or splits at the same k, which is a change of resolution, not evidence against it. The test now asks for some program
of each half to match (r >= 0.7) in at least half of the splits. Programs that fail even this, such as an *Egfr / Cd44* program,
are not found in either half and stay failed.

**Private and genomic.** Eleven programs are made of neighbouring genes. The per-cell check sorts them:

| Sample | Region (genes in the data) | Nuclei with the region raised | In unrelated samples, at most | Genes raised, held-out | Program's cells in the region | Verdict | Paper (exome, inferCNV) |
|---|---|---|---|---|---|---|---|
| KPC_3379 | chr5 3.4–9.2 Mb, *Cdk6*, *Abcb1a*, *Abcb1b* (40) | 94 % | 6 % | 82 % | 96 % | pass | amplification, clonal |
| KPC_3600 | same | 14 % | 6 % | 90 % | 90 % | pass, narrowly | amplification in a subclone of 13 % |
| KPC_3421S | same | 1.5 % (31 nuclei) | 6 % | 95 % | 86 % | fail: too few nuclei; the nuclei do not look like this sample | not reported |
| KPC_3323 | chr9 6.9–8.1 Mb, *Yap1*, *Birc2*, *Birc3* (14) | 28 % | 7 % | 57 % | 73 % | fail: region not raised as a whole | *Yap1* amplification in a clone of 48 % |
| KPC_3323, 3441, 3767 | four other regions (15–56) | 0.5–3 % | 1–17 % | 18–61 % | 17–100 % | fail: few nuclei, not in halves, not raised as a whole, or as high elsewhere | none |

"In unrelated samples" leaves out the samples of the same shared group. For KPC_3379 and KPC_3600 the largest of the others is
KPC_3323, which itself has 6 % of nuclei with the chr5 region raised (below), so the negative control for KPC_3600 is not clean
and it passes only because 6 % is below half of its 14 %.

What this shows about the method:

- The two chr5 amplifications the paper reports pass, including the subclone (14 % of malignant nuclei against the paper's
  13 %; neither is a fraction of the whole tumour). They contain *Cdk6* and *Abcb1a/b*, candidate resistance genes; whether they
  cause resistance was not tested here.
- **The paper's *Yap1* amplification fails.** Once shallow nuclei are no longer picked by chance (a nucleus needs at least 10
  counts in the region), 28 % of KPC_3323's nuclei have the region raised, but only 57 % of its genes are raised on held-out
  genes. An earlier version of the check, without the depth correction, gave 79 % and called it borderline. The region has 14
  genes in the data; on regions this short a gain is hard to see in expression, and this one is not seen.
- **The held-out test removes the circularity of picking cells and testing genes on the same counts.** It does not separate a
  gain from neighbouring genes that are co-regulated for other reasons, and a strong result on a few nuclei can still fail other
  checks (KPC_3421S: 95 % on held-out genes, 31 nuclei).
- A program can exist and still fail: NMF finds the chr5 block in KPC_3421S, but the checks reject it.
- NMF does not find everything. KPC_3323 has 123 nuclei (6 %) with the chr5 region raised and no program for it; that was seen
  only by scoring the region directly with `region_scores`, so none of the program checks apply to it. The *Myc* amplification
  the paper reports in KPC_3421L is two genes, which no block test can see.
- The cut-offs were chosen before this dataset was run, but four rules were changed after seeing its results, so this is not
  a clean test: samples of the same shared group are left out of the negative control; a half of a region whose median is 0
  uses its mean; a cell needs at least 10 counts in the region (a reviewer showed shallow cells were picked by chance), which made
  the checks stricter and turned *Yap1* from borderline to fail; and the halves test was first made one-to-one in both halves and
  then relaxed to a match in each half, because the one-to-one version rejected programs that were stable across random starts.

## Limits

- Expression only. No copy number was called and no DNA analysed. A raised region at 3x the median detects high-level gains;
  gains of one or two copies and deletions are not seen. The malignant label came partly from inferCNV, so inferCNV agreement
  is not independent, and subclones without a copy-number change cannot appear among "malignant" cells defined that way.
- Shares are of malignant nuclei, not of the tumour; purity is not modelled. Ambient RNA and doublets between libraries
  processed on the same day (KPC_3379 and KPC_3600 share a library date) were not tested.
- "The cells look like this sample" can penalise a real subclone that is also in a different state (KPC_3600: 74 % against
  91 % for its other nuclei).
- Sex is handled only through sex-gene flags; the samples differ in sex.
- The cut-offs (3 samples, Jaccard 0.2, 50 cells, 80 % of the region, 20 expressed genes, 3x the median) are choices. They are parameters of the
  functions and should be fixed before looking at the result.
- A region needs enough expressed genes: on targeted panels most amplicons have too few.
