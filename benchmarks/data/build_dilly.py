"""build_dilly.py — combine the converted Dilly et al. 2024 tumours (convert_dilly.R) into one AnnData of raw counts.

obs: the authors' metadata (cell_type, treatment, treatment_status, Phase, sample_id, ...) + 'label' = cell_type, 'group' (Vehicle,
Early Vehicle, Early MRTX1133, MRTX1133 resistant; from GEO sample titles), 'sample'. Genes: union over tumours (missing = 0).

    python build_dilly.py        (from benchmarks/data; env cnmfgpu)
"""
import glob
import os

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp

GROUP = {"3323": "MRTX1133 resistant", "3379": "MRTX1133 resistant", "3421L": "MRTX1133 resistant", "3421S": "MRTX1133 resistant",
         "3441": "MRTX1133 resistant", "3600": "MRTX1133 resistant", "3395": "Vehicle", "3422": "Vehicle", "3518": "Vehicle",
         "3587": "Vehicle", "3716": "Vehicle", "3767": "Early MRTX1133", "3777": "Early MRTX1133", "3917": "Early MRTX1133",
         "3920": "Early Vehicle", "3947": "Early Vehicle", "3975": "Early Vehicle"}
parts = []
for m in sorted(glob.glob("dilly/converted/*_counts.mtx")):
    pre = m[: -len("_counts.mtx")]
    X = sp.csr_matrix(scipy.io.mmread(m).T, dtype=np.float32)
    genes = open(pre + "_genes.txt").read().split("\n")[:X.shape[1]]
    bc = open(pre + "_barcodes.txt").read().split("\n")[:X.shape[0]]
    meta = pd.read_csv(pre + "_meta.csv", index_col=0).loc[bc]
    a = sc.AnnData(X=X, obs=meta, var=pd.DataFrame(index=genes))
    tum = os.path.basename(pre).split("_KPC_")[1]
    a.obs["sample"], a.obs["group"] = f"KPC_{tum}", GROUP[tum]
    a.var_names_make_unique()
    parts.append(a)
    print(tum, a.shape, a.obs.cell_type.value_counts().to_dict(), flush=True)
A = sc.concat(parts, join="outer", fill_value=0)
A.obs["label"] = A.obs.cell_type.astype(str)
for c in A.obs.columns:
    if A.obs[c].dtype == object:
        A.obs[c] = A.obs[c].astype(str)
A.write_h5ad("dilly/dilly_kpc_snrnaseq.h5ad", compression="gzip")
print(A.shape, A.obs.group.value_counts().to_dict(), A.obs.label.value_counts().to_dict())
