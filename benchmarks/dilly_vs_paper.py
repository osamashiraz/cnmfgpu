"""
dilly_vs_paper.py — recurring programs of run_dilly_malignant.py against the metaprogram gene lists of Dilly et al. 2024 (Table S8).

Table S8 is not redistributed here. Download the paper's supplementary files (PMC11528210), save Table S8 as a CSV with one column
per metaprogram (Cell cycle, Classical, Hypoxia, Mesenchymal, Neural-like progenitor, pEMT; 50 genes each) and pass its path.
Output: results/dilly/malignant/metaprograms_vs_paper.csv (genes shared between the two 50-gene lists).

    python benchmarks/dilly_vs_paper.py table_s8.csv      (env cnmfgpu)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "dilly", "malignant")


def main(path):
    P = pd.read_csv(path)
    paper = {c: set(P[c].dropna()) for c in P.columns}
    tp = json.load(open(os.path.join(OUT, "tumour_programs.json")))
    names = list(tp)
    J = np.array([[len(set(tp[x]) & set(tp[y])) / len(set(tp[x]) | set(tp[y])) for y in names] for x in names])
    D = 1 - J
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), t=0.8, criterion="distance")
    rows, n = [], 0
    for cl in sorted(set(lab)):                                   # same order as metaprograms.csv
        mem = [names[i] for i in np.flatnonzero(lab == cl)]
        if len({x.rsplit("_P", 1)[0] for x in mem}) < 3:
            continue
        n += 1
        genes = list(pd.Series([g for x in mem for g in tp[x]]).value_counts().index[:50])
        rows.append({"metaprogram": f"MP{n}", "top_genes": ", ".join(genes[:6]), **{p: len(set(genes) & g) for p, g in paper.items()}})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "metaprograms_vs_paper.csv"), index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
