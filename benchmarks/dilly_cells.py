"""Malignant-cell cells of notebooks/06_dilly.ipynb (used by build_compare_notebooks.py; results from run_dilly_malignant.py)."""

LOAD = """M = os.path.join(HERE, "results", "dilly", "malignant")
mc = pd.read_parquet(os.path.join(M, "cells.parquet"))
mprog = [c for c in mc.columns if c.startswith("P") and c[1:].isdigit()]
mP = pd.read_csv(os.path.join(M, "programs.csv"))
MP = pd.read_csv(os.path.join(M, "metaprograms.csv"))
TT = pd.read_csv(os.path.join(M, "treatment_tests.csv"))
PT = pd.read_csv(os.path.join(M, "per_tumour_usage.csv"), index_col=0)
mks = pd.read_csv(os.path.join(M, "k_selection.csv"))
ms = json.load(open(os.path.join(M, "summary.json")))
tum = a.obs.groupby("sample").agg(sex=("sex", "first"), group=("group", "first"), nuclei=("label", "size"),
                                  malignant=("label", lambda s: int((s == "malignant").sum())))
GORDER = ["Early Vehicle", "Early MRTX1133", "Vehicle", "MRTX1133 resistant"]
tum["group"], tum["sex"] = tum.group.astype(str), tum.sex.astype(str)
display(tum.sort_values("group", key=lambda s: s.map(GORDER.index)))
print(ms)"""

STANDARD_SCORES = """# standard approach: score the paper's state genes in malignant nuclei, average per tumour (tumour = replicate)
from scipy.stats import ttest_ind
SETS = {"classical (Tff1 Tff2 Muc5ac Spdef Creb3l1)": ["Tff1", "Tff2", "Muc5ac", "Spdef", "Creb3l1"],
        "mesenchymal (Zeb1 Snai1 Vim)": ["Zeb1", "Snai1", "Vim"],
        "pEMT (Ybx1 Sox4 Jun Junb Jund)": ["Ybx1", "Sox4", "Jun", "Junb", "Jund"]}
m = a[a.obs.label == "malignant"].copy()
for k, g in SETS.items():
    sc.tl.score_genes(m, [x for x in g if x in m.var_names], score_name=k, random_state=0)
ts = m.obs.groupby("sample")[list(SETS)].mean().join(tum[["group", "sex"]])
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, k in zip(axs, SETS):
    sns.stripplot(data=ts, x="group", y=k, order=GORDER, hue="sex", ax=ax, size=7, jitter=0.15)
    ax.set_title(k, fontsize=10); ax.set_xlabel(""); ax.set_ylabel("Mean score per tumour"); ax.tick_params(axis="x", rotation=30)
    for t, r in [("Early MRTX1133", "Early Vehicle"), ("MRTX1133 resistant", "Vehicle")]:
        print(f"{k:45s} {t:20s} vs {r:14s} p = {ttest_ind(ts.loc[ts.group == t, k], ts.loc[ts.group == r, k]).pvalue:.3f}")
plt.tight_layout(); plt.show()"""

KSEL_M = """fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(mks.k, mks.stability, "o-", color="k"); ax.axhline(0.8, ls="--", c="grey", lw=0.8); ax.axvline(ms["k"], c="tab:red", lw=1)
ax.set_xlabel("k"); ax.set_ylabel("Stability"); ax.set_title(f"Malignant nuclei: k = {ms['k']}"); plt.tight_layout(); plt.show()
cols = ["program", "top_genes", "mean_usage", "hallmark", "classical_genes_in_top100", "mesenchymal_genes_in_top100", "pEMT_genes_in_top100",
        "cycling_genes_in_top100", "amplified_genes_in_top100", "top_tumour", "top_tumour_share", "best_metaprogram", "jaccard"]
display(mP[cols].fillna(""))"""

MP_TABLE = """display(MP.fillna(""))"""

PER_TUMOUR = """order = tum.sort_values("group", key=lambda s: s.map(GORDER.index)).index
H = PT.loc[order, mprog]
fig, ax = plt.subplots(figsize=(14, 5.5))
sns.heatmap(H, cmap="Greys", vmin=0, vmax=0.5, ax=ax, cbar_kws={"label": "Mean usage in tumour"},
            xticklabels=[f"{p} ({mP.set_index('program').top_genes[p].split(', ')[0]})" for p in mprog],
            yticklabels=[f"{s} ({tum.group[s]}, {tum.sex[s][0]})" for s in order])
for y in np.cumsum(tum.group.value_counts().reindex(GORDER).values)[:-1]:
    ax.axhline(y, c="tab:red", lw=1)
ax.set_title("Malignant programs per tumour"); plt.tight_layout(); plt.show()"""

TESTS = """g = PT.groupby("group")[mprog].mean().reindex(GORDER).T.round(3)
t = TT.pivot(index="program", columns="test", values=["log2_ratio", "q"]).round(3)
t.columns = [f"{a_} {b_}" for a_, b_ in t.columns]
g = g.join(t)
g.insert(0, "top genes", mP.set_index("program").top_genes.str.split(", ").str[:5].str.join(", "))
g.insert(1, "top tumour (share)", mP.set_index("program").apply(lambda r: f"{r.top_tumour} ({r.top_tumour_share:.2f})", axis=1))
display(g)"""

UMAP_M = """fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a_, col in zip(ax, ["sample", "group"]):
    for l, d in mc.groupby(col):
        a_.scatter(d.umap1, d.umap2, s=0.5, label=l, rasterized=True)
    a_.legend(markerscale=10, fontsize=7, bbox_to_anchor=(1, 1)); a_.axis("off"); a_.set_title(f"Malignant nuclei, standard UMAP: {col}")
plt.tight_layout(); plt.show()
sel = ["P2", "P4", "P10", "P13", "P15", "P17", "P19", "P20"]
fig, axs = plt.subplots(2, 4, figsize=(14, 6.5))
for ax, p in zip(axs.ravel(), sel):
    o = np.argsort(mc[p].to_numpy())
    ax.scatter(mc.umap1.to_numpy()[o], mc.umap2.to_numpy()[o], c=mc[p].to_numpy()[o], s=0.5, cmap="viridis", vmin=0,
               vmax=max(np.quantile(mc[p], 0.995), 0.1), rasterized=True)
    ax.set_title(f"{p}: " + ", ".join(mP.set_index("program").top_genes[p].split(", ")[:3]), fontsize=8); ax.axis("off")
plt.tight_layout(); plt.show()"""

INTERP = """## 6. Malignant programs vs the paper

Samples, not animals, are the unit below (17 samples; KPC_3421L / S are probably one mouse). Pooled k = 20 is the edge of the k grid
(stability 0.84; k = 14 has 0.89), and 15 of the 20 pooled programs take >= 30 % of their usage from one sample.

**Agreement.**
- **Hypoxia** (P15: *Ndrg1, Bnip3, Egln1/3, Vegfa, Slc2a1*; metaprogram in 3 samples) and **cell cycle** (metaprogram MP7 *Top2a, Tpx2,
  Cenpp* in 9 samples) — two of the paper's metaprograms. The pooled program P10 carries cycling genes (*Top2a* rank 21, *Mki67* 31;
  G2-M) but its leading genes are not cell-cycle genes, 52 % of its usage is from KPC_3421L, and it carries *Myc* and *Pvt1* — it reads
  as the Myc-amplified clone the paper reports in that tumour plus cycling, not as a clean cycling program.
- **Classical**: one gastric / foveolar program (P2: *Anxa10, Cldn18, Capn13, Tnfrsf11b*), but 68 % of its usage is from one female
  tumour (KPC_3767) and it carries *Xist*. P18 contains *Gkn2* (rank 12), *Tff1* (17) and *Tff2* (44) but is led by mitochondrial genes
  and has no Hallmark term: a mitochondrial-read program with secretory-gene RNA, not the paper's classical state.
- **EMT / mesenchymal**: P4 (*Fn1, Hmga2, Tnc, Adam12, Ngf*; EMT + TNF-NF-kB). P13 is neural-like (*Lingo2, Nrxn1, Cdh2, Synpr*; *Zeb1*
  rank 28, *Vim* 46) and 52 % from one tumour (KPC_3975); the paper relates its neural-like signature to the classical state, which
  this analysis does not reproduce.
- **Programs of neighbouring genes that match amplifications the paper found by exome sequencing and inferCNV**: P17 = *Cdk6, Pex1,
  Ankib1, Krit1, Akap9, Abcb1a, Abcb1b* (chr5: 3.4–9.2 Mb), 74 % of its usage from resistant KPC_3379 and also found by per-sample NMF
  in KPC_3600 and KPC_3421S; P19 = *Yap1, Birc2, Birc3* with neighbours (chr9: 6.9–8.1 Mb; 5 of its top 12 genes are elsewhere), 47 %
  from resistant KPC_3323 and seen in that tumour only. No copy-number test was done here: the amplicon identity comes from the paper,
  and an expression program alone does not show an amplification.
- The **immune signal inside 'malignant' nuclei** (P7: *Ptprc, Dock2, Ctss, Mertk*; metaprogram in 7 samples) is the paper's immune MP
  that they dropped.

**Not reproduced / weaker.**
- **Treatment direction at 3 days is not reproduced.** The group means move as in the paper (P2 0.02 -> 0.23, P13 0.19 -> 0.01), but
  each is carried by one tumour: P2 is 0.63, 0.04, 0.04 in the three treated tumours (0.02–0.03 in vehicle), and P13 is 0.51, 0.04,
  0.02 in the three vehicle tumours. Only P4 falls in a consistent way (vehicle 0.08, 0.07, 0.03; treated 0.01, 0.01, 0.04; q = 0.41).
  No effect passes FDR (3 vs 3; best q = 0.35). The early vehicle tumours are all male and two of three early MRTX1133 tumours are
  female (*Xist* in P2; *Uty / Ddx3y / Eif2s3y* in P11, itself mostly one tumour).
- **pEMT is not recovered as one program.** Candidate components are split — ribosomal / Myc targets (P14), heat-shock / AP-1 (P20:
  *Hspa1a/b, Jun, Jund, Sox4*; also the usual signature of dissociation or nuclei-preparation stress), mitochondrial (P18) — and
  *Ybx1* is in no top-100 list. This is not a like-for-like test: the paper's shares (60 % pEMT, 30 % mesenchymal) come from
  template-based state calls, not NMF usage, and its full gene lists (Table S8) were not retrieved.
- **Scoring the paper's state genes per tumour gives no significant effect either** (p = 0.15–0.84; 3–5 genes per state, 3 vs 3).
  A null result with this design is uninformative for both methods.
- *Kras* and *Myc* amplifications are not separate programs (see P10 above).

**Added by NMF (exploratory).**
- **Lower in resistant than in vehicle tumours** (6 vs 5 samples; BH q < 0.1): P8 (*Egfr, Itga2, Mecom, Hmgcs1*; cholesterol / mTORC1;
  mean 0.20 -> 0.03) and P12 (*Sox6, Rora, Nr5a2, Pkhd1*; 0.10 -> 0.008). Student t on logit usage gives q = 0.009 and 0.003; a
  reviewer's re-test gave q = 0.02 (Welch) and 0.06 (rank test), 0.02–0.08 with KPC_3421L / S averaged as one animal. P12's matching
  metaprogram is found by per-sample NMF in 4 of 5 vehicle tumours and in no resistant tumour. Vehicle tumours were harvested after
  days to weeks and resistant tumours after 42–224 days, so treatment is confounded with tumour age and size; these are not shown to
  be states lost at resistance. P7 (immune-like) is higher in resistant samples (q = 0.07), most likely immune contamination.
- **Contamination inside the authors' malignant class**: CAF-like (P6, collagens), endothelial-like (P16) and immune (P7) programs,
  plus sex-gene programs.
- **Tumour specificity is explicit**: only 9 of 20 pooled programs match a cross-sample metaprogram (Jaccard >= 0.2), and only 50 of
  the 132 per-sample programs fall in a metaprogram — which is why the paper used per-tumour NMF and metaprograms (with robustness
  filters that are not applied here). P1 (lncRNA / *Gm* genes) is not interpreted."""


def cells(md, code):
    return [md("## 6. Malignant nuclei (58,039): programs, metaprograms, treatment\n"
               "`run_dilly_malignant.py`: pooled cnmfgpu on the authors' malignant nuclei (k 6–20), plus an approximation of the paper's design (without its robustness filters) — cnmfgpu per sample (k 4–9) and Jaccard clustering of the 132 sample programs into metaprograms (>= 3 samples). Treatment effects use the tumour sample as the replicate (logit mean usage, Student t-test, BH within comparison, hit = q < 0.1)."),
            code(LOAD),
            md("### Standard approach: the paper's state genes scored per tumour"), code(STANDARD_SCORES),
            md("### cnmfgpu: pooled malignant programs"), code(KSEL_M),
            md("### The paper's design: per-tumour NMF -> metaprograms"), code(MP_TABLE),
            md("### Programs per tumour and treatment"), code(PER_TUMOUR), code(TESTS), code(UMAP_M),
            md(INTERP)]
