"""summarize.py — collect benchmarks/results/<dataset>/ into tables (and per-program engine agreement from the saved runs).

    python benchmarks/summarize.py      (env cnmfgpu)  -> benchmarks/results/summary.csv, engine_agreement.csv, printed tables
"""
import glob
import json
import os

import numpy as np
import pandas as pd

import cnmfgpu as cg

HERE = os.path.dirname(os.path.abspath(__file__))
rows, agree = [], []
for d in sorted(glob.glob(os.path.join(HERE, "results", "*", "summary.json"))):
    s = json.load(open(d))
    name = s["dataset"]
    rows.append(s)
    k = s["k_chosen"]
    runs = os.path.join(HERE, "runs", name)
    pz = {}
    for run in ("gpu", "sklearn"):
        f = glob.glob(os.path.join(runs, run, f"{run}.gene_spectra_score.k_{k}.dt_*.txt"))
        dt = float(f[0].split(".dt_")[1].replace(".txt", "").replace("_", "."))
        pz[run] = cg.ConsensusNMF(runs, run).load(k, dt)
    m = cg.match(pz["sklearn"].spectra_z, pz["gpu"].spectra_z)
    use = pz["gpu"].usage.mean()
    for r in m.itertuples():
        agree.append({"dataset": name, "sklearn_program": r.a, "gpu_program": r.b, "r": round(r.r, 4), "mutual": r.mutual,
                      "gpu_program_mean_usage": round(float(use[r.b]), 4)})
S = pd.DataFrame(rows)
A = pd.DataFrame(agree)
S.to_csv(os.path.join(HERE, "results", "summary.csv"), index=False)
A.to_csv(os.path.join(HERE, "results", "engine_agreement.csv"), index=False)
pd.set_option("display.width", 250)
print(S.T.to_string())
big = A[A.gpu_program_mean_usage >= 0.01]
print(A.groupby("dataset").agg(programs=("r", "size"), mutual=("mutual", "sum"), r_median=("r", "median")).to_string())
print("programs used by >= 1 % on average:", big.groupby("dataset").agg(n=("r", "size"), mutual=("mutual", "sum"), r_min=("r", "min")).to_string())
