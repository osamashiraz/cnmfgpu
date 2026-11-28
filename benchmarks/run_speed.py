"""
run_speed.py — time the factorisation step of one k with every engine, on the public benchmark data.

Same prepared input, same k (the benchmark's chosen k), same 30 restarts and seeds for each engine:
  gpu            cnmfgpu batched PyTorch engine on the GPU (device='auto')
  torch_cpu      the same engine on the CPU (device='cpu')
  sklearn_1      original cNMF (scikit-learn), one process
  sklearn_N      original cNMF, N worker processes (cNMF's factorize_multi_process)
'minutes' is the factorize step only (reading the prepared matrix, all restarts, writing the spectra); gene selection, combine and
consensus are the same cNMF code for every engine and are not timed. Tolerances are each engine's default (PyTorch 1e-6, cNMF 1e-4).

    python benchmarks/run_speed.py [workers]      (env cnmfgpu; default workers = 8) -> results/speed.csv
"""
import os
import platform
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_lib as C  # noqa: E402
import cnmfgpu as cg  # noqa: E402

K = {"pbmc3k": 10, "paul15": 12, "visium_lymph_node": 16}

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rows = []
    for name, k in K.items():
        a = C.load(name)
        with tempfile.TemporaryDirectory() as tmp:
            for label, dev, w in (("gpu", "auto", 1), ("torch_cpu", "cpu", 1), (f"sklearn_{workers}", "sklearn", workers), ("sklearn_1", "sklearn", 1)):
                c = cg.ConsensusNMF(tmp, label)
                c.prepare(a, [k], n_restarts=30, seed=14)
                c.factorize(device=dev, workers=w)
                rows.append({"dataset": name, "cells": c.meta["cells"], "genes": c.meta["genes"], "k": k, "restarts": 30, "engine": label,
                             "device": c.meta["factorize"]["device"], "processes": w, "minutes": c.meta["factorize"]["minutes"]})
                print(rows[-1], flush=True)
    T = pd.DataFrame(rows)
    T["speedup_vs_sklearn_1"] = (T.dataset.map(T[T.engine == "sklearn_1"].set_index("dataset").minutes) / T.minutes).round(1)
    T["machine"] = platform.processor() + " / " + platform.machine() + f", {os.cpu_count()} cores"
    T.to_csv(os.path.join(C.HERE, "results", "speed.csv"), index=False)
    print(T.to_string(index=False))
