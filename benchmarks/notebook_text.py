"""Curated text for the comparison notebooks (written after reviewing the results in results/<dataset>/compare/; see LITERATURE.md)."""

TEXT = {}

TEXT["pbmc3k"] = dict(
    title="PBMC 3k — standard tutorial vs cnmfgpu",
    reference="""**What the standard analyses report.** Seurat tutorial: 9 clusters — naive CD4 T (*IL7R, CCR7*), memory CD4 T (*IL7R, S100A4*),
CD14+ monocytes (*CD14, LYZ*), B (*MS4A1*), CD8 T (*CD8A*), FCGR3A+ monocytes (*FCGR3A, MS4A7*), NK (*GNLY, NKG7*), DC (*FCER1A, CST3*),
platelets (*PPBP*). scanpy tutorial: 8 clusters (CD4 T not split; 'Megakaryocytes' for platelets) — the labels used here.""",
    labels_note="Labels = the scanpy tutorial's annotation (2,638 cells): Louvain clusters of the same cells, named by marker genes — so agreement with them is a consistency check, not independent ground truth.",
    markers=["IL7R", "CCR7", "S100A4", "CD14", "LYZ", "MS4A1", "CD8A", "FCGR3A", "MS4A7", "GNLY", "NKG7", "FCER1A", "CST3", "PPBP"],
    agreement="""**Agreement.** In this run (seed 14) 7 of 8 tutorial cluster labels are separated by a program (AUROC >= 0.9): CD14 monocytes
(*LYZ, S100A9, CD14*), FCGR3A monocytes (*FCGR3A, LST1, MS4A7*), B (*CD79B, MS4A1*), NK (*NKG7, PRF1, GZMB*), dendritic cells (*FCER1A,
CLEC10A*) and megakaryocytes / platelets (*PF4, PPBP*; 15 cells). CD4 T cells are separated (0.98) by P1, a **ribosomal-protein program**
(*RPS12, RPS25, EEF1A1*; *CD3D* rank 26, *IL7R* rank 35; mean usage 0.49 over all cells): a translation / background axis that is highest
in resting T cells, not a T-cell identity program. 16–44 of each program's top-50 genes are also the tutorial's top-50 Wilcoxon markers
for that label. Dominant program vs labels: ARI 0.71 (Leiden 0.63) but NMI 0.77 (Leiden 0.79) — the two scores disagree, so neither
method is clearly closer to the labels. The count depends on the random restarts: over 11 seeds it is 6.8 of 8 on average, for both
engines.""",
    missed="""**Missed / weaker.** CD8 T cells have no program of their own (AUROC 0.898): they use the ribosomal program (0.59) plus the NK /
cytotoxic program (0.27). Seurat's naive vs memory CD4 split (*CCR7* vs *S100A4*) is not a separate program at the chosen k. One very
sparse program (0.3 % of usage) has no clear biology. **Replication: only 4 of 10 programs are found again in random halves of the
cells** (ribosomal, CD14 monocyte, NK / cytotoxic, FCGR3A monocyte); the B-cell program reaches r 0.69–0.70 against the 0.7 cut-off;
the dendritic, cell-cycle, pDC / plasma and platelet programs rest on 15–40 cells and are not found in halves (r 0.06–0.56).""",
    novel="""**Added by NMF (candidates; none of the three is found again in random halves).** (1) A **pDC / plasma-cell program**
(*LILRA4, CLEC4C, SERPINF1, IGJ, TNFRSF17, MZB1*) — two rare cell types that the tutorials fold into DC or B clusters. (2) A
**cell-cycle program** (*BIRC5, TOP2A, CCNB1*; E2F targets) used by a few cycling lymphocytes. (3) Mixtures are explicit: dendritic
cells use their own program (0.53) plus the CD14-monocyte program (0.18); B cells carry part of the ribosomal program (0.20).""",
)

TEXT["paul15"] = dict(
    title="paul15 myeloid progenitors — Paul et al. 2015 vs cnmfgpu",
    reference="""**What the paper and tutorial report.** 19 clusters of Lin- c-Kit+ Sca1- progenitors: an erythroid gradient C1–C7 (*Car2,
Klf1* -> *Hba-a2*), megakaryocyte (*Pf4, Itga2b, Vwf*), early GMP (*Flt3, Irf8*), DC (*Cd74*, MHC-II), basophil (*Prss34*), monocyte
(*Irf8, Csf1r*), neutrophil (*Mpo, Elane, Cebpe*), eosinophil (*Prg2*), a lymphoid / NK outlier (*Ccl5*); early progenitors *Gata2,
Meis1, Apoe*. Key claim: progenitors are already primed to one of seven fates; no mixed-lineage progenitors.""",
    labels_note="Labels = the paper's 19 clusters (as shipped with scanpy) collapsed to lineages (Ery, MEP, Mk, GMP, DC, Baso, Mo, Neu, Eos, Lymph). The clusters were derived from the same expression data.",
    markers=["Gata2", "Apoe", "Car1", "Klf1", "Hba-a2", "Pf4", "Itga2b", "Flt3", "Cd34", "Irf8", "Csf1r", "Mpo", "Elane", "Cd74", "Prss34", "Ccl5"],
    agreement="""**Agreement.** 7 of 9 lineage labels with >= 10 cells are separated by a program (AUROC >= 0.9): erythroid (P1 *Car1, Mt1/2*),
MEP (P5 *Gata2, Apoe, Nfe2, Runx1* — the paper's early-progenitor genes; P5 is also used by megakaryocyte, early erythroid and the
*Prss34 / Mcpt8*-positive cells), GMP (*Cd34, Flt3*), neutrophil (P6 *Elane, Mpo, Prtn3, Ctsg*), megakaryocyte (*Pf4, Vwf*), DC (*Cd74,
H2-Aa, Batf3*) and lymphoid / NK (*Ccl5, Lck, Cd7*). **Erythroid cells use three overlapping programs in order** — P5 (*Gata2 / Apoe*),
P1 (*Car1*; peaks in cluster 5Ery) and P4 (*Hba-a2*, haem metabolism; highest in 1Ery and falling step by step to 6Ery) — consistent
with the paper's erythroid gradient. The order follows clusters derived from the same data; it is not time or lineage proof. Dominant
program vs labels: ARI 0.45 (Leiden 0.33), NMI 0.59 (Leiden 0.57).""",
    missed="""**Missed / weaker.** Monocytes are partial (AUROC 0.897, below the 0.9 cut-off): they use the granulocyte program P6 (0.28) and
the *Irf8 / Csf1r / Ly6c2* program P3 (0.30). The 'Baso' label is partial (0.82): in scanpy's version of the data its 369 cells are
largely monocyte-like (*Csf1r, Irf8* among the label's top markers) and use P3 (0.34), while *Prss34* and *Mcpt8* sit in the top 100
of P5 without leading a program — so this result says as much about the label as about NMF. Eosinophils are too few to test. ARI is
higher at k 5–6 (0.63; k 6 has stability 0.79), where lineages are not yet split. Only 6 of 12 programs are found again in random
halves of the cells.""",
    novel="""**Further structure (not independently validated).** A **cycling program** (*Mki67, Rrm1*) concentrated in erythroid and MEP
cells (mean usage 0.15 and 0.14; <= 0.08 elsewhere), a ribosomal / translation program and an ER / secretory program (*Canx, Hyou1,
Pdia6*) on the myeloid side. Programs along a differentiation gradient are a decomposition of a continuum, not discrete states.""",
)

TEXT["visium_lymph_node"] = dict(
    title="Visium human lymph node — standard spatial analysis vs cnmfgpu",
    reference="""**What standard analyses report.** The scanpy spatial tutorial gives ~10 Leiden clusters with little annotation (*CR2* marks
a follicle cluster). Cell2location (Kleshchevnikov et al. 2022) resolves B follicles, T zones, germinal centres (dark / light zone, FDC,
Tfh), an activation zone, vessels and a spatially segregated interferon-response B population.""",
    labels_note="No published spot labels: labels = the standard pipeline's Leiden clusters named by scoring 4–6 marker genes per region. They are not ground truth (two of them turn out to be mis-named, see below), and Leiden agrees with them by construction.",
    markers=["MS4A1", "CR2", "FDCSP", "STMN1", "CD3E", "CCR7", "CCL19", "IGKC", "JCHAIN", "LYVE1", "MARCO", "ACKR1", "COL1A1", "ACTA2", "ISG15"],
    agreement="""**Consistency with the annotated regions (one section, n = 1).** Programs carry the expected genes of B follicles (P1 *MS4A1,
CD19, CXCL13, FCER2*), T zone (P2 *TRAC, IL7R, CCL19, TCF7*), a proliferation program in round follicle-centre areas (P6 *HMGB2, STMN1,
PTTG1*; germinal centres inferred from shape, no H&E overlay), plasma cells (P7 *IGKC, IGHG1, XBP1*), a medullary sinus program that
mixes macrophage and sinus-endothelium genes (P8 *SIGLEC1, MARCO, LYVE1, STAB2, CD209*) and vascular endothelium including HEV markers
(P10 *ACKR1, VWF, PLVAP, MADCAM1*). **Only 5 of 16 programs are found again in random halves of the spots**: B (P1), T (P2),
proliferation (P6), plasma (P7) and a mitochondrial-gene program (P9), r 0.71–0.84. The interferon program (P15, r 0.67–0.68) and P8,
P11, P12 (0.58–0.62) fall just under the 0.7 cut-off; the others are lower. Random halves of neighbouring spots are not independent
samples, so even this is optimistic. Usage is spatially smooth (median Moran's I 0.53), which describes the pattern and does not
validate it. Usage is not a cell-type proportion; use deconvolution (cell2location, RCTD) for proportions.""",
    missed="""**Missed / weaker.** The endothelium / HEV label is partial (0.84) and its program is the least spatially coherent of the named
ones (Moran's I 0.23) — vessels are thin and share spots with T-zone cells. Five programs that together take about a third of all
usage are not interpreted (P3 immediate-early genes, P4 glycolysis / ribosomal, P5 stromal / macrophage mix, P12 inflamed stroma, P13
no pattern). Automatic PanglaoDB names are mostly wrong for this tissue ('osteoclasts', 'hepatic stellate', 'Sertoli').""",
    novel="""**Candidates added by NMF (none is found again in split halves).** (1) An **FDC / light-zone program** (P11 *CR2, FDCSP, CLU*
with *RGS13, BCL6*) inside follicle centres. (2) An **interferon-stimulated-gene program** (P15 *ISG15, IFIT1, MX1, OAS1*; Moran's I
0.89); cell2location reports an interferon B-cell region, but the correspondence was not tested here. (3) Small fibroblast (P14
*COL1A1, COL3A1, SFRP2*) and smooth-muscle / pericyte (P16 *ACTA2, MYH11, TAGLN*; mean usage 0.008) programs. **Two marker-scored
cluster names are wrong**: the 'smooth muscle' cluster is best matched by the mitochondrial-gene program P9 (origin undetermined —
technical, or cell-dense / high-OXPHOS tissue), and the 'fibroblasts / capsule' cluster by the inflamed-stroma program P12 (*CCL20,
CXCL5, SERPINE1*), not by the collagen program. This is why the '7 of 9 labels' count is not a measure of accuracy.""",
)

TEXT["baron_human"] = dict(
    title="Human pancreas (Baron et al. 2016, GSE84133) — published annotation vs cnmfgpu",
    reference="""**What the paper reports.** 14 human populations: alpha (*GCG*), beta (*INS, IAPP*), delta (*SST*), gamma / PP (*PPY*),
epsilon (*GHRL*), acinar (*CPA1, PRSS1*), ductal (*KRT19*), quiescent stellate (*RGS5, ADIRF, FABP4*), activated stellate (collagens),
endothelial, macrophage, mast, T / B, Schwann (*SOX10, PLP1*). Within-type structure: a ductal continuum from mucous genes (*MUC1, TFF1,
TFF2*) to ion transport (*CFTR*); a beta-cell gradient from maturation (*UCN3*) to ER stress (*HERPUD1, HSPA5, DDIT3*); a second,
immune-activated stellate state with cytokines.""",
    labels_note="Labels = the authors' assigned clusters (4 donors, 8,569 cells; populations with >= 10 cells). No batch / donor correction is applied in either pipeline.",
    markers=["GCG", "INS", "IAPP", "SST", "PPY", "GHRL", "PRSS1", "CPA1", "KRT19", "CFTR", "MUC1", "COL1A1", "RGS5", "PLVAP", "C1QA", "TPSAB1", "SOX10"],
    agreement="""**Agreement.** 12 of 13 labels are separated by some program (AUROC >= 0.9), but the 13 labels map to only 11 programs:
**9 populations have a program of their own** — beta (*IAPP, INS, NKX6-1*), alpha (*GCG, PCSK2, TM4SF4*), delta (*SST, LEPR*), acinar
(*CLPS, CELA3A, PRSS1*), endothelial, quiescent (*RGS5, ADIRF*) and activated stellate (collagens), macrophage, mast. Gamma (255 cells)
and epsilon (18) are separated only through the delta program (0.94, 0.93), and Schwann cells (13) through a myeloid program (0.98) —
these three have no program (see Missed). **Paper-level substructure**: ductal cells split into an ion-transport program (*CFTR, SLC4A4,
SERPINA5*) and a second ductal program (*KRT19, KRT7, LAMC2, S100A*), as in the paper's ductal continuum; a cytokine-producing
stellate program (*IL6, IL11, CSF3, INHBA, CXCL3*) resembles the paper's immune-activated stellate state but is carried by one donor
(see Missed). Dominant program vs labels: ARI 0.66 (Leiden 0.46; Leiden gave 23 clusters for 13 labels, which lowers its ARI), NMI
0.79 (Leiden 0.76) — close.""",
    missed="""**Missed / weaker.** No program for gamma (*PPY*), epsilon (*GHRL*) or Schwann cells. Ductal is partial (0.89) because it is
split in two. No separate beta ER-stress program at this k. **Donor effects are large**: alpha cells are split by donor between two
programs (the *PDK4 / MUC13* program has mean usage 0.59 and 0.47 in alpha cells of donors 3 and 1, 0.05 in donor 2); the *DLK1 / MEG3 /
CDKN1C* beta program is 0.57 in donor 4 and 0.10–0.21 in the others; the cytokine stellate program is 0.56 in activated stellate cells
of donor 3 and 0.03 in donor 2. With 4 donors these cannot be told from donor biology or handling. In a leave-one-donor-out check (run
separately; its tables are not part of this repository) the cytokine stellate program was not found without donor 3 (best r 0.51).""",
    novel="""**Candidate states (not tested across donors).** A REG / acinar program (*REG3A, OLFM4, ALDOB, C3, CFB*) inside acinar cells
(88 % of acinar cells come from one donor), a squamous / mucous ductal program (*KLK6, KRT13, MUC4, SERPINB5*), and a cycling program
(*TOP2A, BIRC5*).""",
)

TEXT["byrnes"] = dict(
    title="Developing mouse pancreas (Byrnes et al. 2018, GSE101099) — standard analysis vs cnmfgpu",
    reference="""**What the paper reports.** E12.5 / E14.5 / E17.5 mouse pancreas. Epithelium: acinar (*Reep5*), ductal, Ngn3+ endocrine
progenitors (*Neurog3, Btbd17*), a **novel Fev-high endocrine progenitor** (*Fev, Pax4, Chgb, Neurod1*; no Ngn3, no hormones; Fev+/Pax4+
earlier, Fev+/Chgb+ later), alpha (*Gcg*, alpha-branch *Peg10*), beta (*Ins1*, beta-branch *Gng12*). Mesenchyme: mesothelium (*Wt1,
Upk3b, Msln*), VSM (*Acta2, Tagln*), *Stmn2*+, *Cxcl12*+, *Sfrp1/2 Barx1*+, splenic (*Nkx2-5, Tlx1*), proliferating; mesothelium ->
mesenchymal progenitors -> VSM and other branches.""",
    labels_note="No cell labels are deposited: labels = standard-pipeline Leiden clusters named with marker sets (4 samples, 14,458 cells after QC: one sample at E12.5, two at E14.5, one at E17.5; no batch correction). Agreement with them is a consistency check.",
    markers=["Cpa1", "Ptf1a", "Sox9", "Spp1", "Neurog3", "Btbd17", "Fev", "Pax4", "Chgb", "Gcg", "Peg10", "Ins1", "Gng12", "Upk3b", "Wt1", "Col1a2", "Acta2", "Pecam1", "Ptprc"],
    agreement="""**Agreement.** 10 of 12 annotated Leiden populations are separated by a program (AUROC >= 0.9); a 13th 'unassigned' bin (3,482
cells, 88 % from the E12 sample) is not a population. Acinar (*Cpa1, Ptf1a*), ductal / trunk (*Spp1, Sox9, Krt18*), **Ngn3+
progenitors** (*Neurog3* rank 1, *Btbd17* rank 2, *Pax4* rank 4), beta (*Ins1/2, Iapp*; *Gng12* rank 30), mesothelium (*Upk3b, Wt1,
Cav1, Aldh1a2*), mesenchyme (*Dcn, Postn, Col1a2*), endothelium, erythroid, neural crest. The cluster that marker scoring named
'Fev-high' (619 cells) is separated by P7 (*Gcg, Irx2, Ttr, Pyy, Tmem27*; AUROC 0.997), but that cluster mixes *Fev*+ / *Chgb*+
progenitor-like cells with *Gcg*+ / *Arx*+ alpha cells (no cluster was named alpha), so this is not recovery of the paper's Fev-high
state (see Missed). **Stage**: within mesenchyme-labelled cells an early program (P1 *Mdk, Sfrp1, Ptn, Cdkn1c*) has mean usage 0.72 at
E12, 0.65 and 0.71 in the two E14 samples and 0.26 at E17, while a fibroblast program (P2 *Dcn, Postn, Col1a2*) goes 0.04, 0.13,
0.16, 0.60. The two E14 samples agree, but E12 and E17 are one sample each, so a stage effect cannot be separated from a sample
effect.""",
    missed="""**Missed / weaker.** The **Fev-high progenitor is not a program of its own**: *Pax4* (rank 4) and *Fev* (rank 68) sit in the
Ngn3+ program and *Chgb* in P7. *Sfrp2 / Barx1* mesenchyme and E17 mesothelium (*Msln*) are not separate programs; splenic mesenchyme
(*Nkx2-5, Tlx1*) was not found, and whether enough such cells are present was not determined; delta / epsilon cells are too few. Immune
(0.80) and pericyte / smooth muscle (0.84) are partial because these annotations are mixtures.""",
    novel="""**Further structure (known biology; unreplicated).** The single 'immune' annotation resolves into small programs with the
genes of macrophages (*C1qa, Mrc1*), monocytes (*Ccr2, Lyz2*), mast cells (*Cpa3, Hdc*), basophils (*Mcpt8*), neutrophils (*S100a8/9,
Ltf, Ngp*), granulocyte progenitors (*Elane, Mpo*), B progenitors (*Vpreb1, Igll1, Cd79a*), T / ILC (*Il7r, Ltb, Cd160*), DC (*H2-Ab1,
Cd74*) and megakaryocytes (*Gp5, Gp6*). These are expected fetal haematopoietic cells, not new findings; several programs rest on very
few cells (2, 5, 23 and 24 cells with usage > 0.5 for the four smallest) and most of their usage comes from the single E17 sample.
Also a neural-crest / enteric-neuron program (*Phox2a, Dlx2, Hmx2, Stmn3*), a cycling program shared across compartments, and a rare
acinar-maturation program (*Cela2a, Ctrb1, Zg16*; mean usage 0.011 at E17).""",
)

TEXT["dilly"] = dict(
    title="KPC tumours on MRTX1133 (Dilly et al. 2024, GSE269313) — published analysis vs cnmfgpu",
    reference="""**What the paper reports.** 68,479 nuclei, 17 KPC tumours (early vehicle 3, early MRTX1133 3 days 3, endpoint vehicle 5,
MRTX1133-resistant 6). Compartments: malignant, CAF, TAM, EC, pericytes (non-malignant fractions unchanged by treatment). Malignant
programs from per-tumour NMF grouped into metaprograms: cell cycle, hypoxia, classical (*Tff1, Tff2, Muc5ac*; *Spdef, Creb3l1*),
mesenchymal (*Zeb1, Snai1, Vim*; EMT, high KRAS signalling), a new partial-EMT (pEMT: stress, translation, OXPHOS, Myc; *Ybx1, Sox4,
Jun*) and a neural-like progenitor signature. Early MRTX1133 depletes mesenchymal and enriches classical cells; resistant tumours are
pEMT (60 %) and mesenchymal (30 %); amplifications of *Kras, Myc, Yap1, Cdk6, Abcb1a/b* co-evolve.""",
    labels_note="Labels = the authors' cell_type annotation (all nuclei); malignant-nucleus programs compared with the paper's states and treatment groups. 17 samples; KPC_3421L and KPC_3421S have identical survival and tumour-volume records and are probably two lesions of one mouse (16 animals).",
    markers=["Krt19", "Epcam", "Col1a1", "Pdgfra", "Adgre1", "C1qa", "Pecam1", "Rgs5", "Tff1", "Muc5ac", "Vim", "Zeb1", "Mki67"],
    agreement="""**Agreement (all nuclei, k = 10).** All five annotated compartments have a program: CAF (*Col1a2, Col3a1, Bnc2*; AUROC
1.0), endothelium (*Pecam1, Emcn, Cyyr1*; 1.0), TAM (*Ptprc, Mertk, Dock2*; 1.0), pericytes (*Pdgfrb, Pde3a, Dlc1*; 1.0); 27–37 of the
top-50 genes overlap the standard markers. As in the paper, gene lists are long, intron-rich genes typical of nuclei (snRNA-seq).
Malignant nuclei split into several programs (section 6), so 'malignant' as one label is partial (0.89).""",
    missed="""**Missed / weaker (all nuclei).** At k = 10 the malignant compartment gets four tumour-skewed programs rather than the
paper's states; the states only appear when malignant nuclei are factorised on their own (section 6). ARI is low for both methods
(0.17 program vs 0.05 Leiden) because 85 % of nuclei are malignant and both split them by tumour.""",
    novel="""**Added by NMF (all nuclei).** A shared ribosomal / translation program (*Tpt1, Ly6a*, ribosomal; Myc targets) and a program of
neighbouring chr5 genes (*Cdk6, Abcb1b, Akap9*) already visible at k = 10; details and the treatment analysis in section 6.""",
)
