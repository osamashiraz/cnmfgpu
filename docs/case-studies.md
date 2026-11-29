# Case studies

Where cnmfgpu was tested, grouped by the question asked. Click a study to open it. Each one says what matched the study and what the
programs show that clustering misses. Numbers and methods are in
[benchmarks](benchmarks.md), [examples](examples.md) and [states inside a cluster](states-within-clusters.md).

**What NMF gives that clustering does not.** A cluster puts each cell in one group. A program is a set of genes, and a cell can
use several at once. So programs can show a gradient that clustering cuts into bins, an activity shared by several cell types
(cycling, interferon, hypoxia), a small group of cells that never forms its own cluster, and a technical or donor effect as a
separate axis instead of mixed into the clusters. Programs also miss things: populations of tens of cells and states defined by
a few genes usually have no program.

**What recurs.** Across the tumour sections, the programs without a cluster are mostly the same kinds: cycling, interferon or
activated-immune programs, and small populations such as mast cells, neutrophils, nerve and enteroendocrine cells. "No cluster"
means no 10x cluster at its default resolution separates the program's cells; small populations and activities spread over
many clusters score low against any cluster by construction, and a finer clustering might find some of them. Xenium panels are
designed around marker genes, so recovering cell types on them is expected.

![What clustering shows, and what NMF programs add](img/shines.png)

Top row: what clustering shows. Bottom row: what programs add. 1: a gradient in paul15 that Leiden cuts into steps. 2: a
colon-cancer section where a stem-like program follows the glands across 10x clusters and enteroendocrine cells have no
cluster. 3: a pooled fit of tumour cells returns tumour identity, while per-tumour fits recover the paper's six metaprograms.

**How much of the published biology NMF confirms.**

| Study | Reference | Confirmed by a program (AUROC >= 0.9) | Partly (0.75–0.9) |
|---|---|---|---|
| PBMC 3k | tutorial cell types | 7 of 8 | 1 |
| Baron pancreas | authors' 13 populations | 12 of 13 (9 with a program of their own) | 1 |
| paul15 | paper's lineages | 7 of 9 | 2 |
| Byrnes developing pancreas | named clusters | 10 of 13 | 3 |
| Visium lymph node | named regions | 7 of 9 | 1 |
| Dilly KPC tumours | authors' compartments; paper's metaprograms; paper's drivers in the sequenced tumours | 4 of 5 compartments; 6 of 6 metaprograms; 2 of 4 drivers (both *Cdk6 / Abcb1* gains; not *Yap1* or *Myc*) | 1 compartment |
| Araujo lung tumours | paper's described tumour states; all its clusters | 4 of 4 described states; 5 of 8 clusters | 3 clusters |
| 10x Xenium sections (6) | 10x graph-based clusters | 122 of 147 | 19 |

**Where NMF goes beyond the published analysis.** Programs show what one label per cell cannot: activities shared across cell
types, gradients, small populations without a cluster, and donor or technical effects as their own axis (each study below). In
the Dilly tumours, the per-tumour programs point to raised chr5 *Cdk6 / Abcb1* expression in nuclei of two resistant tumours
where the paper reports no amplification (123 and 31 nuclei); this rests on expression only and is not confirmed.

**Shared and private.** In the disease studies with several tumours, programs are sorted into shared and private, and private
ones made of neighbouring genes are checked as possible genomic changes. See [shared and private programs](shared-and-private.md).

## Healthy tissue

*Question: what are the baseline programs of a tissue — its cell types, and the activities they share in homeostasis and development?*

<details>
<summary><b>PBMC 3k</b> — blood, scRNA-seq (scanpy / Seurat tutorial)</summary>

- **Matched:** programs for CD14 and FCGR3A monocytes, B cells, NK / cytotoxic cells, dendritic cells and platelets; 7 of 8 tutorial labels separated.
- **Shown by programs, missed by clustering:** a cell-cycle program and a pDC / plasma-cell program (*LILRA4*, *CLEC4C*, *MZB1*) in cells that have no cluster of their own. Neither was found again in random halves of the data, so both are candidates only.
- **Missed by NMF:** CD8 T cells (they use the cytotoxic and a ribosomal program, no program of their own); naive against memory CD4.
</details>

<details>
<summary><b>Baron human pancreas</b> — scRNA-seq, 4 donors (GSE84133)</summary>

- **Matched:** 9 of the authors' 13 populations have their own program (beta, alpha, delta, acinar, endothelial, two stellate states, macrophage, mast); 12 of 13 are separated.
- **Shown by programs, missed by clustering:** ductal cells run along a continuum between a *CFTR* ion-transport program and a *KRT19* program, as the paper describes. Donor effects appear as their own programs (an alpha-cell program at 0.59 and 0.47 of usage in two donors and 0.05 in a third), which clustering mixes into the cell types.
- **Missed by NMF:** gamma (255 cells), epsilon (18) and Schwann (13) cells.
- **States inside cell types:** of the within-cell-type programs that pass the checks, most are carried by one donor; see [states inside a cluster](states-within-clusters.md).
</details>

<details>
<summary><b>paul15 bone marrow</b> and <b>Byrnes developing pancreas</b> — differentiation and development (scRNA-seq)</summary>

- **Matched:** paul15: erythroid, megakaryocyte, neutrophil, monocyte-progenitor, dendritic and lymphoid programs. Byrnes: acinar, ductal / trunk, Ngn3+ progenitors (*Neurog3* is the top gene), beta, mesenchyme, endothelium.
- **Shown by programs, missed by clustering:** erythroid cells use three overlapping programs in order (*Gata2 / Apoe*, then *Car1*, then *Hba-a2*): a gradient that clustering cuts into bins. In the developing pancreas, mesenchyme shifts from an early program (0.65–0.72 of usage at E12–E14) to a fibroblast program (0.60 at E17) inside one cluster.
- **Missed by NMF:** the paper's Fev-high endocrine progenitor. The order of programs is not time, and E17 is one sample.
</details>

<details>
<summary><b>Tissue sections</b> — Visium lymph node, Xenium 5K mouse brain (10x)</summary>

- **Matched:** lymph node: B follicles, T zone, plasma cells, sinus and vascular programs in the expected places.  Brain: excitatory and inhibitory neurons, oligodendrocytes, astrocytes.
- **Shown by programs, missed by clustering:** in the lymph node, an interferon-response program (*ISG15*, *IFIT1*) and a follicular-dendritic-cell program (*CR2*, *FDCSP*) that sit inside larger clusters; two marker-named clusters turn out to be a mitochondrial-gene and an inflamed-stroma program.
- **Missed or doubtful:** two tiny programs in the brain section (33 and 12 cells) carry gut-epithelium genes and are probably artefacts.
- **Speed:** 2.1 min per k on a laptop GPU for the 63,000-cell brain section, against 21 min with cNMF on 8 processes.
</details>

<details>
<summary><b>Human pancreas, healthy</b> — Xenium, 377 genes, 103,901 cells (10x Genomics public data)</summary>

No published study; compared with 10x's own 19 graph-based clusters. 103,471 cells fitted, eight values of k in 5.1 min, k = 16.
- **Matched:** 16 of 19 clusters have a program: acinar, ductal (*CFTR*), a second ductal group (*KRT7*, *TM4SF4*), endothelial, fibroblast, pericyte, smooth muscle, macrophage, T cell and islet programs.
- **Shown by programs, missed by clustering:** five programs have no cluster. Four are small populations: mast cells (*KIT*, *CPA3*; 174 cells), neutrophils / monocytes (*S100A12*, *FCN1*; 331), nerve (*SNCG*, *PMP22*; 160) and cycling cells (*MKI67*, *TOP2A*; 82). The fifth is a stress-response program inside acinar cells (*GDF15*, *MDM2*, *MYC*, *FAS*; 4,126 cells).
- **Where clusters and programs disagree:** 10x splits acinar cells into five clusters; two have no separating program and two have top genes that look like off-target signal.
- **Visium HD pancreas (8 µm bins; 303,713 bins fitted; six values of k from 4 to 15 in 7.8 min):** a separate section. Only k = 4 reaches the stability cut-off: stroma, acinar / *REG* genes, islets and nerve. 10x's 13 clusters are finer, and 5 have a program. At 8 µm, bins mix cells, and these programs are compartments, not cell types.
</details>

## Disease

*Questions: what are the baseline programs of the diseased tissue — the tumour cells and their surroundings — and which programs change after treatment?*

<details>
<summary><b>Dilly KPC pancreatic tumours, with and without MRTX1133</b> — snRNA-seq, 17 tumours from 16 mice (GSE269313)</summary>

**Disease baseline (all nuclei, and malignant nuclei of untreated tumours)**
- **Matched:** fibroblast, endothelial, macrophage and pericyte compartments (AUROC 1.0). Inside the malignant nuclei, with NMF run per tumour, all six of the paper's metaprograms come back (cell cycle, hypoxia, classical, mesenchymal, neural-like progenitor, partial EMT; 23–31 of 50 genes shared with the paper's lists).
- **Shown by programs, missed by clustering:** clustering splits malignant nuclei by tumour, so shared states are hidden; programs that recur across tumours show them.

**Shared and private programs** ([how](shared-and-private.md))
- **Shared:** of 132 per-tumour programs, 50 are shared across at least 3 mice, in 11 groups; none is shared after shuffling gene names. Six groups match the paper's metaprograms; about half of the groups are not tumour-cell states (immune, collagen, ribosomal, and the chr5 block).
- **Private:** 62 programs belong to one mouse and 20 to two. 32 pass the robustness checks, 4 are borderline and 46 fail. Those that pass are mostly a tumour's own version of a shared state; passing means reproducible, not malignant. Most failures are not found in halves of the cells or are used by fewer than 50 cells.
- **Private and genomic:** eleven programs are runs of neighbouring genes. Two pass the cell-by-cell check, and both are regions the paper found amplified: chr5 *Cdk6 / Abcb1a / Abcb1b* in 94 % of one resistant tumour's malignant nuclei and in a subclone of 14 % of another's (the paper's inferCNV: 13 %); the second passes only narrowly. The paper's *Yap1* amplification is not recovered: its region has 14 genes and fails the whole-region test.
- **What a private genomic program means:** possibly a clone inside that tumour with more copies of a stretch of chromosome. This one contains *Cdk6* and *Abcb1a/b*, candidate resistance genes, in two of five resistant mice and none of eleven others; tumour age differs between the groups, and whether the gain causes resistance was not tested.

**After treatment**
- **Beyond the paper (expression only, not confirmed):** the chr5 region is also raised in 123 nuclei (6 %) of a third resistant tumour, seen only by scoring the region directly (no program, so no program checks apply), and in 31 nuclei of a fourth, where NMF finds a program that fails the checks. The paper reports neither; both rest on expression alone.
- **Not reproduced:** the shift after 3 days of treatment (3 tumours against 3, differing in sex).
- **Missed:** the *Myc* amplification the paper reports in one tumour is two genes, too few for a block.
</details>

<details>
<summary><b>Araujo KRAS G12C lung tumours under RAS inhibitors</b> — scRNA-seq, 34 tumours, 3–8 per arm (GSE270541)</summary>

**Disease baseline (vehicle tumours)**
- **Matched:** the paper's vehicle-dominant TC2 state, which it describes as high-MAPK, by a glycolytic program (*Ldha*, *Pkm*, *Hmga1*; AUROC 0.92; 47–52 % of usage; MAPK target genes are not among its top genes) and its proliferative state (cycling, 8–11 %).

**After treatment**
- **Matched:** the paper clustered the tumour cells and did not use NMF; its four described states each have a program. The mucinous program (*Tff1*, *Tff2*, *Agr2*) is 0.6–1.7 % of usage in vehicle tumours and 33–70 % in rechallenged tumours; the inflammatory state is an interferon / MHC class I program, 3–4 % in vehicle and 14–55 % under active-state inhibitors; sotorasib changes little.
- **Shown by programs, missed by clustering:** three clusters the paper does not describe have few counts per cell (3,400–8,700 against 14,000–41,000) and are a depth program or mixtures of other programs, so they may be depth and not states. Cycling is spread over two clusters. Usage per tumour gives a number that can be tested across tumours (3–5 per arm with at least 200 tumour cells; 30 of 50 arm-by-program t-tests on logit usage pass q < 0.05, with the correction applied within each arm over its 10 programs).
- **Limit:** one cell line; replicates are tumours, not independent models.
- **Shared and private:** not tested; per-tumour fits were not run. All 34 tumours come from one cell line, but subclonal copy-number changes can still arise in the line or under treatment. In the pooled fit the one gene block flagged is the MHC locus, a co-regulated gene family and not copy number.
</details>

<details>
<summary><b>Human pancreatic cancer</b> — Xenium, 474 genes, 190,965 cells; and a second pancreas section, 140,702 cells (10x Genomics public data)</summary>

No published study; compared with 10x's graph-based clusters. Pancreatic cancer: 187,593 cells fitted in 7.5 min, k = 16. Second section: 97,127 cells in 2.9 min, k = 16; its disease state is not confirmed from the 10x page, but it has a large cycling program and a squamous-like epithelial program.

**Disease baseline**
- **Matched:** 18 of 21 clusters (cancer) and 26 of 28 (second section) have a program: acinar, ductal, fibroblast, endothelial, T cell, B and plasma cell, macrophage, islet, mast cell.
- **Tumour-cell programs:** an inflammatory epithelial program (*CFB*, *CXCL2*, *BIRC3*, *GDF15*), a *KRT7 / TNC / FLNA* program and a gastric-type program (*TFF2*, *DMBT1*, *GPX2*); in the second section a squamous-like program (*SERPINB3*, *COL17A1*, *GPRC5A*).
- **Shown by programs, missed by clustering:** in the cancer section, cycling cells (*MKI67*, *TOP2A*; 1,073 cells), tissue-resident macrophages (*LYVE1*, *MARCO*; 1,285) and smooth muscle (799) have a program but no cluster. In the second section, dendritic cells (*CD1C*, *CLEC10A*; 820).
- **Cells left out:** 43,575 cells of the second section have fewer than 20 counts and were not fitted.
</details>

<details>
<summary><b>Human colon and colorectal cancer</b> — Xenium, 425 genes, 587,115 cells; Visium, two sections (10x Genomics public data)</summary>

No published study for these sections; compared with 10x's graph-based clusters. Xenium: 560,594 cells fitted, eight values of k in 16.1 min, k = 20.

**Disease baseline**
- **Matched:** 16 of 23 clusters have a program: proliferating epithelium, differentiated epithelium, fibroblasts (*COL1A1*, *INHBA*), macrophages, T cells with *CTLA4 / FOXP3*, cytotoxic cells, plasma and B cells, endothelium, pericytes, smooth muscle, mast cells.
- **Shown by programs, missed by clustering:** seven programs have no cluster. The largest is a stem-like program (*LGR5*, *ASCL2*; 73,622 cells) that is spread over nine clusters. The others are an activated dendritic-cell and interferon program (*CXCL10*, *IDO1*, *CCR7*, *CD83*, *CLEC9A*; 7,390 cells), an inflammatory program (*CXCL1*, *IL1B*, *CCL20*; 1,853), neutrophils (3,985), glia (3,768), enteroendocrine cells (*CHGA*, *NEUROD1*; 1,648) and enteric neurons (1,109).
- **Visium:** on the two spot-level sections 4 of 8 and 6 of 13 clusters have a program. Spots are mixtures of cells, so a program without a cluster is expected there and is not evidence of something missed.
- **Visium HD (8 µm bins; 429,224 bins fitted; six values of k from 4 to 15 in 9.3 min):** the stability rule picks k = 6, six broad compartments: epithelium, smooth muscle, fibroblasts, endothelium, macrophages, enteric neurons (*VIP*, *TAC1*). They match 8 of 10x's 15 clusters; the finer clusters are not split at this k. The epithelial and fibroblast programs follow counts per bin (r 0.34 and −0.35).
</details>

<details>
<summary><b>Human lung cancer</b> — Xenium 5K, 278,328 cells; Xenium 377 genes, 162,254 cells; Visium (10x Genomics public data)</summary>

No published study; compared with 10x's graph-based clusters. Xenium 5K: 257,782 cells and 5,001 genes fitted, five values of k in 31.9 min, k = 25. Xenium 377: 137,905 cells in 4.0 min, k = 16.

**Disease baseline**
- **Matched:** 25 of 32 clusters (5K) and 21 of 24 (377 genes) have a program: tumour epithelium (*NKX2-1*), alveolar type 1 and type 2 cells, ciliated and secretory airway cells, fibroblast subtypes, endothelium, macrophage subtypes, T, B, plasma and mast cells, and a neuroendocrine group (*ASCL1*, *GRP*).
- **Shown by programs, missed by clustering:** in the 5K section an interferon-response program (*CXCL9*, *CXCL10*, *CXCL11*, *IDO1*; 1,340 cells) and nerve (*NEFL*, *PRPH*; 286 cells) have no cluster; S phase and mitosis come out as two programs. In the 377-gene section, alveolar type 1 cells (*AGER*, *RTKN2*; 1,641 cells) and adventitial fibroblasts have no cluster.
- **Depth:** three tumour-epithelium programs in the 5K section follow counts per cell (r 0.39 to 0.50), so part of that split may be depth.
- **Visium:** 3 of 11 clusters have a program and 17 of 25 programs have no cluster, as expected for spots.
</details>
