"""
dilly_shared_private.py — shared and private programs in the malignant nuclei of Dilly et al. 2024 (GSE269313), with the
package functions: cg.recurrence on the per-tumour fits of run_dilly_malignant.py, then cg.private_checks on every program
that is not shared.

    python benchmarks/dilly_shared_private.py      (env cnmfgpu; gene positions: benchmarks/data/download_gene_positions.sh)
    -> results/dilly/malignant/shared_private_programs.csv, shared_groups.csv, recurrence_null.json, private_checks.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_lib as C  # noqa: E402
import cnmfgpu as cg  # noqa: E402

OUT = os.path.join(C.HERE, "results", "dilly", "malignant")
RUNS = os.path.join(C.HERE, "runs", "dilly_malignant")
POS = os.path.join(C.HERE, "data", "mouse_gene_positions.tsv")


def main():
    a = C.load("dilly")
    m = a[a.obs.label == "malignant"].copy()
    sc.pp.filter_genes(m, min_cells=10)
    fits = {}
    for s in sorted(m.obs["sample"].unique()):
        c = cg.ConsensusNMF(RUNS, f"tumour_{s}")                    # fitted by run_dilly_malignant.py (k 4-9)
        fits[s] = c.saved_consensus(C.choose_k(c.k_selection()))
    means = pd.Series(np.asarray(m.X.mean(0)).ravel(), index=m.var_names)
    rec = cg.recurrence(fits, min_samples=3, jaccard=0.2, gene_means=means, n_null=500,
                        individual={"KPC_3421L": "KPC_3421", "KPC_3421S": "KPC_3421"})       # two lesions of one mouse
    rec.programs.to_csv(os.path.join(OUT, "shared_private_programs.csv"), index=False)
    rec.groups.drop(columns="genes").to_csv(os.path.join(OUT, "shared_groups.csv"), index=False)
    json.dump(rec.null, open(os.path.join(OUT, "recurrence_null.json"), "w"), indent=1)
    print(json.dumps(rec.null)); print(rec.programs.status.value_counts().to_string())
    pos = cg.read_gene_positions(POS)
    pos = pos[pos.chromosome.isin([str(i) for i in range(1, 20)] + ["X"])]
    grp = m.obs.groupby("sample", observed=True).group.first()
    other_cells = {"acinar RNA": r"^(Ctrb1|Prss2|Cpa1|Cela1|Cela2a|Cel|Pnlip|Rbpjl|Reg1|Reg2|Try4|Try5|Cpb1)$",
                   "immune RNA": r"^(Ptprc|Dock2|Lcp1|Lcp2|Coro1a|Cd52|Laptm5|Myo1f|Csf3r|Fcer1g|Tyrobp|Ctss|Cd74|Arhgap15|Apbb1ip)$"}
    rows = []
    for s in fits:
        only = list(rec.programs[(rec.programs["sample"] == s) & (rec.programs.status != "shared")].program)
        blocks = cg.gene_blocks(fits[s], pos)
        only = sorted(set(only) | {str(p) for p in blocks.index[blocks.block]})      # shared programs that are gene blocks too
        if not only:
            continue
        P = rec.programs
        mine = P[P["sample"] == s].set_index("program").group
        partners = {p: sorted(set(P[P.group == mine[p]]["sample"]) - {s}) for p in mine.index}
        t = cg.private_checks(fits[s], m, "sample", s, os.path.join(RUNS, "private_checks"), gene_pos=pos, only=only, shared_with=partners,
                              gene_classes=other_cells)
        t.insert(0, "group", grp[s]); t.insert(0, "sample", s)
        t["status"] = rec.programs[rec.programs["sample"] == s].set_index("program").status.reindex(t.index.astype(str)).values
        rows.append(t.reset_index())
        pd.concat(rows).to_csv(os.path.join(OUT, "private_checks.csv"), index=False)
        print(s, len(t), "checked;", int(t.robust.sum()), "robust", flush=True)


if __name__ == "__main__":
    main()
