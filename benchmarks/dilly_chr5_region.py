"""
dilly_chr5_region.py — per-nucleus check of the Cdk6 / Abcb1 region in the malignant nuclei of Dilly et al. 2024 (GSE269313).

Independent of NMF. For every malignant nucleus: counts of the 40 expressed genes of chr5 3.0-9.5 Mb (GRCm39, Ensembl) divided by the
nucleus' total counts, as a ratio to the median over all malignant nuclei. A nucleus is "high" above 3x. This is expression only; it
is not a copy-number call. Output: results/dilly/malignant/chr5_region_per_tumour.csv

    python benchmarks/dilly_chr5_region.py      (env cnmfgpu)
"""
import os

import anndata as ad
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REGION = ("Cdk6 Gm17590 Gm42435 Fam133b 1700109H08Rik Rbm48 2510017J16Rik Pex1 Gatad1 Gm43825 4833413G10Rik Ankib1 Krit1 Lrrd1 Mterf1a "
          "Akap9 Cyp51 Mterf1b Fzd1 Cdk14 Cldn12 Gtpbp10 Cfap69 Steap2 Steap1 Zfp804b Steap4 Gm15731 Sri Adam22 Dbf4 Slc25a40 Rundc3b "
          "Abcb1a Gm5106 Abcb1b Abcb4 Crot Tmem243 Dmtf1").split()      # in genomic order


def main():
    a = ad.read_h5ad(os.path.join(HERE, "data", "dilly", "dilly_kpc_snrnaseq.h5ad"))
    a = a[a.obs.cell_type == "malignant"].copy()
    tot = np.asarray(a.X.sum(1)).ravel()
    X = a[:, REGION].X.toarray()
    ratio = X.sum(1) / tot
    ratio = ratio / np.median(ratio)
    high = ratio > 3
    smp = a.obs["sample"].values
    rest = ~np.isin(smp, list(pd.Series(high).groupby(smp).mean().loc[lambda s: s > 0.01].index))     # tumours without a high fraction
    ref = (X[rest].sum(0) + 1) / tot[rest].sum()
    rows = []
    for s in sorted(set(smp)):
        m = smp == s
        k = m & high
        up = int((np.log2(((X[k].sum(0) + 1) / tot[k].sum()) / ref) > 1).sum()) if k.sum() >= 20 else np.nan
        rows.append({"sample": s, "group": a.obs.loc[m, "group"].iloc[0], "library_date": a.obs.loc[m, "sn_rnaseq_library_prep_date"].iloc[0],
                     "nuclei": int(m.sum()), "high_nuclei": int(k.sum()), "pct_high": round(100 * k.sum() / m.sum(), 1),
                     "median_ratio": round(float(np.median(ratio[m])), 2), "region_genes_2x_in_high_nuclei_of_40": up})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(HERE, "results", "dilly", "malignant", "chr5_region_per_tumour.csv"), index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
