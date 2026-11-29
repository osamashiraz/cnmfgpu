# What standard analyses report (reference for the comparisons)

Compiled 2026-11-12 from primary sources by a literature agent; items marked NOT RETRIEVED could not be verified. Reviewed 2026-11-26:
the gene lists used to score the papers' states in the notebooks are short lists chosen for this benchmark, not the papers' full lists.

## PBMC 3k
- Seurat tutorial (https://satijalab.org/seurat/articles/pbmc3k_tutorial): 9 clusters — Naive CD4 T (IL7R, CCR7), CD14+ Mono (CD14, LYZ),
  Memory CD4 T (IL7R, S100A4), B (MS4A1), CD8 T (CD8A), FCGR3A+ Mono (FCGR3A, MS4A7), NK (GNLY, NKG7), DC (FCER1A, CST3), Platelet (PPBP).
- scanpy tutorial (https://scanpy.readthedocs.io/en/stable/tutorials/basics/clustering-2017.html): 8 Leiden clusters (resolution 0.7):
  CD4 T, CD14+ Monocytes, B, CD8 T, NK, FCGR3A+ Monocytes, Dendritic, Megakaryocytes (the labels used here). CD4 T not split.

## paul15
- Paul et al., Cell 2015 (10.1016/j.cell.2015.11.013): 2,730 Lin- c-Kit+ Sca1- myeloid progenitors, 19 clusters: C1–C7 erythroid
  (C7 earliest -> C1 haemoglobin-high; Car2, Klf1, Hba-a2), C8 megakaryocyte (Pf4, Itga2b, Pbx1, Fli1, Vwf), C9–C10 early GMP (C10 Flt3,
  Irf8), C11 DC (Cd74, MHC-II, Irf8, Id2), C12–C13 basophil (Prss34), C14–C15 monocyte (Irf8) [in scanpy's copy of the data the two 'Baso'
  clusters are largely monocyte-like (Csf1r, Irf8) and Prss34 / Mcpt8 are detected mostly in cluster 17; cluster naming not
  re-checked against the paper], C16–C17 neutrophil (Cebpe, Gfi1, Mpo),
  C18 eosinophil (Prg2), C19 lymphoid / NK (Ccl5). Early progenitors: Gata2, Meis1, Apoe, Serpina3f. Key finding: progenitors are
  transcriptionally primed to one of seven fates; no mixed-lineage progenitors.
- scanpy PAGA tutorial: erythroid, neutrophil and monocyte trajectories from stem (Procr); markers as above plus Mcpt8 (baso), Epor,
  Gypa (ery), Csf1r (mono).

## Visium human lymph node
- scanpy spatial tutorial (1.10.x): 10 Leiden clusters with little annotation; CR2 marks one cluster (B follicles / FDC).
- cell2location (Kleshchevnikov et al., Nat Biotechnol 2022, 10.1038/s41587-021-01139-4; bioRxiv v1): T- and B-cell zones, germinal
  centres (dark / light zone, FDC, Tfh), naive-B follicles, an activation zone, a rare pre-GC B compartment, vessels (endothelium,
  VSMC), perivascular zone, and a spatially segregated interferon-response B population.

## Baron et al. 2016 (GSE84133; 10.1016/j.cels.2016.08.011)
- 14 human / 13 mouse populations: alpha, beta, delta, gamma (PP), epsilon, acinar, ductal, quiescent and activated stellate, vascular,
  macrophage, mast, B / cytotoxic T, Schwann (mouse: no acinar).
- Markers: INS / IAPP, CPA1, PDGFRB (stellate), ADIRF / FABP4 (quiescent stellate), collagen I / fibronectin (activated stellate),
  SOX10, S100B, PLP1 (Schwann). TFs: MAFA, NKX6-1 (beta), IRX1 / IRX2 (alpha), HHEX (delta, duct), ARX (alpha, gamma, epsilon).
- Within-population structure: ductal continuum MUC1 / TFF1 / TFF2 (mucous) vs CFTR (ion transport); beta-cell gradient from UCN3 /
  functional genes to ER stress (HERPUD1, HSPA5, DDIT3), possibly isolation-induced; no substructure in alpha cells.

## Byrnes et al. 2018 (GSE101099; 10.1038/s41467-018-06176-3)
- E12.5 / E14.5 / E17.5 mouse pancreas; epithelial, mesenchymal, immune, vascular compartments.
- Mesenchyme: mesothelium (Wt1, Krt19, Upk3b, Msln), VSM (Acta2, Tagln, Myl9), Stmn2+, Cxcl12 / Cxcl13 / Ace2, Sfrp1 / Sfrp2 / Barx1,
  splenic (Nkx2-5, Tlx1), proliferating clusters; mesothelium -> mesenchymal progenitors -> VSM / other branches.
- Epithelium: acinar (Reep5), ductal, Ngn3+ progenitors (Btbd17), a novel Fev-high endocrine progenitor (Fev, Pax4, Chga, Chgb, Neurod1,
  Cldn4, Vim; no Ngn3 / hormones; Fev+/Pax4+ earlier, Fev+/Chgb+ later), alpha (Peg10), beta (Gng12), epsilon; Fev-high cells sit between
  Ngn3+ progenitors and alpha / beta cells.

## Dilly et al. 2024 (GSE269313; 10.1158/2159-8290.CD-24-0177)
- 68,479 nuclei, 17 KPC tumour samples: early vehicle 3, early MRTX1133 (3 days) 3, endpoint vehicle 5, MRTX1133-resistant 6
  (KPC_3421L and KPC_3421S have identical survival and volume records in the deposited metadata: probably two lesions of one mouse).
- Compartments: CAF, TAM, EC, pericytes, epithelial / malignant (58,039 malignant nuclei, called by the authors from inferCNV signal and
  sample-specific clusters); non-malignant fractions unchanged (not re-verified).
- Programs: per-tumour sklearn NMF (k 4–9, 100 runs), robust programs clustered by Jaccard into metaprograms: cell cycle, hypoxia,
  classical (Tff1, Tff2, Muc5ac; Spdef, Creb3l1), mesenchymal (Zeb1, Snai1, Vim; EMT, high KRAS signalling), a new partial-EMT (pEMT)
  state (stress, translation, protein homeostasis, OXPHOS, Myc; Ybx1, Sox4, Jun / Junb / Jund), a neural-like progenitor signature
  related to classical, and an immune MP2 (Ptprc, Ebf1, Mrc1 ...) dropped. Metaprogram gene lists (Table S8) NOT RETRIEVED; the number of
  robust programs and metaprograms was not re-verified. State shares come from template-based state calls, not NMF usage. Amplifications
  were called from exome sequencing and inferCNV (Cdk6 / Abcb1a/b in KPC_3379 and a subclone of KPC_3600; Yap1 in a clone of KPC_3323;
  Myc in KPC_3421L).
- Checked later against the full text and supplement (PMC11528210): Table S8 has 50 genes for each of six metaprograms (cell cycle,
  classical, hypoxia, mesenchymal, neural-like progenitor, pEMT); Table S7A lists KPC_3421 as one mouse; Fig. 4H gives the drivers
  for the snRNA-seq tumours as Cdk6 / Abcb1a/b (KPC_3379; KPC_3600 clone 3, 13 % of malignant cells), Yap1 (KPC_3323 clone 1, 48 %),
  Myc (KPC_3421), none for KPC_3441.
- Treatment: early MRTX1133 depletes mesenchymal and enriches classical cells; resistant tumours are pEMT (60 %) and mesenchymal (30 %);
  cycling cells are classical early and pEMT / mesenchymal at resistance; genetic drivers (Kras, Myc, Yap1, Cdk6, Abcb1 amplification)
  co-evolve with pEMT.

## Araujo et al. 2024 (GSE270541; Cancer Discov; PMID 38975897)
- scRNA-seq of KL2 (KrasG12C, Stk11-deficient) allograft tumours: vehicle, sotorasib, RMC-4998 (G12C(ON)), RMC-4998 + RMC-4550 (SHP2),
  RMC-7977 (multi-RAS), RMC-4998 + RMC-7977 for 7 days (4 mice each); drug release (3); long-term RMC-7977 rechallenge (8, one failed QC).
- Tumour cells were clustered into eight states (TC1–8); no NMF. Described: TC2 dominant in vehicle (42.5–56.1 %) and TC3 proliferative
  (11.7–16.6 %), both with the highest MAPK activity; TC4 inflammatory (JAK-STAT, NF-kB, TNFa) under broad RAS inhibition; TC8 mucinous
  (Tff1–3, Gkn1–3, mucins), 76.3 % of tumour cells on average at rechallenge. Sotorasib: minor impact. TC1, TC5, TC6, TC7 not described
  in the main text.
- The exome-reported Kras G12C amplifications are in other models (KL5, KP2 resistant tumours), not in the scRNA-seq samples.
