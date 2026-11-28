"""Build (and with --execute, run) the example notebooks: 01_simulated.ipynb, 02_states_within_cell_types.ipynb,
03_tissue_section.ipynb, 04_public_xenium_mouse_brain.ipynb.

    python examples/build_examples.py --execute [name]        (env cnmfgpu; 02 needs benchmarks/data/download_pancreas.sh,
                                                               03 needs examples/data/s1_crop.h5ad and s2_crop.h5ad,
                                                               04 needs examples/data/download_mouse_brain.sh)
"""
import os
import subprocess
import sys

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    n.metadata["kernelspec"] = {"name": "cnmfgpu", "display_name": "Python (cnmfgpu)", "language": "python"}
    return n


SIM = [
    "md:# cnmfgpu — 1. Simulated data with known programs\n\nCounts are simulated from 8 known programs: 5 *identity* programs "
    "(each cell has exactly one) and 3 *activity* programs (30 % of cells use one, at 10–50 %). We check that consensus NMF finds them, "
    "how to choose k, and that the GPU engine, the same code on the CPU, and the original cNMF engine (scikit-learn) give the same answer.",
    "import time\nimport numpy as np, pandas as pd, matplotlib.pyplot as plt\nimport cnmfgpu as cg\nprint('device used by default:', cg.pick_device())\n"
    "adata = cg.simulate(n_cells=3000, n_genes=1500, n_identity=5, n_activity=3, genes_per_program=40, seed=0)\nadata",
    "md:## Run cNMF over a range of k (GPU by default)\n`run` = prepare (variance-normalise genes) + factorize (all restarts) + combine. "
    "30 restarts per k; tolerance 1e-6.",
    "c = cg.ConsensusNMF('runs', 'sim_gpu')\nt0 = time.time()\nks = c.run(adata, ks=[5, 6, 7, 8, 9, 10, 12], n_restarts=30, device='auto', n_hvg=1500)\n"
    "print(f'{(time.time() - t0) / 60:.2f} min for 7 values of k')\nks",
    "fig, ax = plt.subplots(figsize=(5, 3.2))\nax.plot(ks.k, ks.stability, 'o-', color='#0072B2'); ax.set_xlabel('k'); ax.set_ylabel('stability (silhouette)', color='#0072B2')\n"
    "ax2 = ax.twinx(); ax2.plot(ks.k, ks.prediction_error, 's--', color='#D55E00'); ax2.set_ylabel('reconstruction error', color='#D55E00')\nplt.tight_layout()",
    "md:Stability stays high up to the true k = 8 and drops when k exceeds the number of real programs; the error keeps falling slowly "
    "(it always does), so it cannot choose k alone.",
    "md:## Consensus programs at k = 8 vs the truth",
    "prog = c.consensus(8)\nm = cg.match(adata.uns['true_spectra'], prog.spectra_tpm)\nprint(m.to_string(index=False))\n"
    "C = cg.corr_rows(adata.uns['true_spectra'], prog.spectra_tpm)\nplt.figure(figsize=(5.5, 4)); plt.imshow(C, cmap='viridis', vmin=0, vmax=1)\n"
    "plt.yticks(range(len(C)), C.index); plt.xticks(range(C.shape[1]), [f'P{p}' for p in C.columns]); plt.colorbar(label='r of gene profiles'); plt.tight_layout()",
    "true_u = pd.DataFrame(adata.obsm['true_usage'], index=adata.obs_names, columns=adata.uns['program_names'])\n"
    "r = [np.corrcoef(true_u[t], prog.usage.loc[adata.obs_names, b])[0, 1] for t, b in zip(m.a, m.b)]\n"
    "print('per-cell usage r with the truth:', dict(zip(m.a, np.round(r, 3))))",
    "md:## The same run on three engines\nOne k, same restarts and seeds: GPU (`auto`), PyTorch on the CPU (`cpu`), and cNMF's original "
    "scikit-learn engine (`sklearn`).",
    "rows = []\nprogs = {}\nfor dev in ['auto', 'cpu', 'sklearn']:\n    e = cg.ConsensusNMF('runs', f'sim8_{dev}')\n    t0 = time.time()\n"
    "    e.run(adata, ks=[8], n_restarts=30, device=dev, n_hvg=1500)\n    progs[dev] = e.consensus(8)\n"
    "    rows.append({'engine': dev, 'device': e.meta['factorize']['device'], 'factorize_min': e.meta['factorize']['minutes'], 'total_min': round((time.time() - t0) / 60, 2)})\n"
    "pd.DataFrame(rows)",
    "for dev in ['auto', 'cpu']:\n    mm = cg.match(progs['sklearn'].spectra_z, progs[dev].spectra_z)\n"
    "    print(dev, 'vs sklearn: all mutual', mm.mutual.all(), ' min r', round(mm.r.min(), 4))",
    "md:**Take-home.** All three engines recover the 8 simulated programs (gene-profile r with the truth > 0.9) and agree with each other; "
    "the GPU engine is the fastest. Use `device='auto'` by default, `device='sklearn'` to reproduce original cNMF exactly.",
]

STATES = [
    "md:# cnmfgpu — 2. Cell states inside annotated cell types (with the checks that make them believable)\n\n"
    "A common next step after clustering and annotation: take one cell type and ask whether its cells differ in *state* (stress, "
    "cycling, maturation, activation). Consensus NMF fitted **inside one cell type** returns gene programs and a usage per cell, and on "
    "the GPU a scan over k takes seconds per cell type. But inside a homogeneous cell type the largest sources of variation are often "
    "**not** states: the donor or sample, RNA from other cell types (ambient RNA, doublets, segmentation bleed), and sequencing depth. "
    "`cg.state_checks` tests each program for these.\n\n"
    "Data: human pancreatic islets, Baron et al. 2016 (GSE84133; 4 donors, 8,569 cells, the authors' cell-type labels). Download with "
    "`benchmarks/data/download_pancreas.sh`. The paper describes a ductal continuum (*CFTR* vs *MUC1 / TFF1*), a beta-cell ER-stress "
    "gradient (*HERPUD1, HSPA5, DDIT3*) and no alpha-cell substructure.",
    "import os, sys, time\nimport numpy as np, pandas as pd, matplotlib.pyplot as plt\nimport cnmfgpu as cg\n"
    "sys.path.insert(0, os.path.abspath('../benchmarks'))\nimport compare_lib as C\n"
    "adata = C.load('baron_human')            # raw counts; obs['label'] = authors' cell type, obs['batch'] = donor\n"
    "pd.crosstab(adata.obs.label, adata.obs.batch)",
    "md:## 1. Fit inside each cell type\nRules fixed before looking: cell types with >= 500 cells; k from 2 to 8, 30 restarts; "
    "k = the largest k with stability >= 0.8 **and k <= cells / 100** (small groups cannot support many programs). Genes: cNMF's 2,000 "
    "over-dispersed genes within the cell type.",
    "TYPES = [t for t, n in adata.obs.label.value_counts().items() if n >= 500]\nfits, rows = {}, []\n"
    "for ct in TYPES:\n    sub = adata[adata.obs.label == ct].copy()\n    c = cg.ConsensusNMF('runs/states', ct)\n    t0 = time.time()\n"
    "    ks = c.run(sub, ks=[2, 3, 4, 5, 6, 7, 8], n_restarts=30, device='auto')\n    sec = time.time() - t0\n"
    "    ok = ks[(ks.stability >= 0.8) & (ks.k <= sub.n_obs / 100)]\n    k = int(ok.k.max())\n    fits[ct] = (c, c.consensus(k))\n"
    "    rows.append({'cell type': ct, 'cells': sub.n_obs, 'seconds for 7 k': round(sec, 1), 'device': c.meta['factorize']['device'], 'k': k,\n"
    "                 **{f'stab k{int(r.k)}': round(r.stability, 2) for r in ks.itertuples()}})\npd.DataFrame(rows).set_index('cell type')",
    "md:Stability is high at k = 2–3 in every cell type. That is not evidence of two or three states: a split by donor or by depth is "
    "also perfectly stable. Stability says a program is reproducible across restarts of the *same cells*, nothing more.",
    "md:## 2. Check every program\n`state_checks` needs the whole dataset (to compare with the other cell types) and the donor column. For "
    "each program: cells with usage >= 0.25, correlation with log counts, the donor that contributes most high-usage cells (and that "
    "donor's share of the cell type), how many donors give the program back when fitted alone, and whether its top genes belong to "
    "another cell type.",
    "pd.set_option('display.max_colwidth', 70); pd.set_option('display.width', 250)\nchecks = {}\nfor ct, (c, prog) in fits.items():\n"
    "    checks[ct] = cg.state_checks(prog, adata, 'label', ct, sample_key='batch', out_dir=f'runs/states/{ct}_donors')\n"
    "T = pd.concat(checks, names=['cell type'])\nT.to_csv('states_baron_checks.csv')\nT",
    "S = T.assign(candidate=T['flags'] == '', rare=T['flags'].str.contains('rare'), other_cell_type=T['flags'].str.contains('other cell type'),\n"
    "             one_donor=T['flags'].str.contains('one sample'), depth=T['flags'].str.contains('depth'), not_replicated=T['flags'].str.contains('not replicated'),\n"
    "             untested=T['flags'].str.contains('untested'))\n"
    "S.groupby(level=0)[['candidate', 'rare', 'other_cell_type', 'one_donor', 'depth', 'not_replicated', 'untested']].sum().assign(programs=S.groupby(level=0).size())",
    "md:## 3. What a donor-carried program looks like\nMean usage of each beta-cell program in each donor. A state should be present in "
    "several donors; a program that is high in one donor and near zero in the others is donor biology or handling.",
    "ct = 'beta'\nc, prog = fits[ct]\ndon = adata.obs.batch.loc[prog.usage.index]\nM = prog.usage.groupby(don.values).mean().T\n"
    "M.index = [prog.names()[p] for p in M.index]\nfig, ax = plt.subplots(figsize=(5.2, 0.42 * len(M) + 1.2))\n"
    "im = ax.imshow(M, cmap='Greys', vmin=0, vmax=0.6, aspect='auto')\nax.set_xticks(range(M.shape[1]), M.columns); ax.set_yticks(range(len(M)), M.index)\n"
    "for i in range(M.shape[0]):\n    for j in range(M.shape[1]):\n        ax.text(j, i, f'{M.iloc[i, j]:.2f}', ha='center', va='center', color='white' if M.iloc[i, j] > 0.3 else 'black', fontsize=8)\n"
    "plt.colorbar(im, label='Mean usage in beta cells'); ax.set_title('Beta-cell programs by donor'); plt.tight_layout()\n"
    "plt.savefig('states_baron_beta_by_donor.png', dpi=150); plt.show()",
    "md:## Take-home\n- The scan is cheap (seconds per cell type), so the cost of this step is in the checks, not the fit.\n"
    "- In this dataset most within-cell-type programs are flagged: carried by one donor, made of another cell type's genes "
    "(acinar enzymes in endocrine cells are the classic ambient-RNA signature of pancreas), or too rare to judge. The tables above are "
    "the result; read the counts there, not from this text.\n"
    "- A program without flags is a **candidate** state: a hypothesis to confirm in other donors or an independent dataset, and by "
    "an orthogonal marker (protein, in situ). With 4 donors, and one donor giving 88 % of acinar cells, nothing here is confirmed.\n"
    "- `samples_found` counts donors whose own fit gives the program back at any k up to the chosen k; `samples_found_same_k` is the "
    "stricter count at exactly that k. Acinar and delta cells have only one donor with >= 200 cells, so replication cannot be tested "
    "there ('replication untested').\n"
    "- For condition effects, average usage per donor / animal and test donors, never cells.",
]


TISSUE = [
    "md:# cnmfgpu — 3. Programs in a tissue section (Xenium 5K, mouse pancreas)\n\n"
    "Two crops of mouse pancreas sections, `s1` and `s2` (one section per animal; raw counts of 4,711 panel genes; cell positions in µm "
    "from the corner of the crop). Each crop is one rectangle holding 30 % of the cells of its section, chosen as the rectangle with "
    "the most acinar cells per mm² and the most transcripts per cell (see `data/README.txt`). Steps: fit cNMF over k on `s1`, choose k, "
    "read the programs by their genes, map their usage, score `s2` with the same programs (projection), and check which programs come "
    "back when `s2` is fitted on its own.",
    "import time, numpy as np, pandas as pd, matplotlib.pyplot as plt, anndata as ad\nimport cnmfgpu as cg\n"
    "s1 = ad.read_h5ad('data/s1_crop.h5ad'); s2 = ad.read_h5ad('data/s2_crop.h5ad')\n"
    "pd.DataFrame({s: {'cells': a.n_obs, 'genes': a.n_vars, 'crop (mm)': '%.1f x %.1f' % tuple(a.obsm['spatial'].max(0) / 1000),\n"
    "                  'median transcripts': int(a.obs.total_counts.median()), 'cells with < 50 transcripts': int(a.obs.low_counts.sum()),\n"
    "                  'acinar-rich cells (%)': round(100 * (a.obs.acinar_fraction >= 0.1).mean(), 1)} for s, a in (('s1', s1), ('s2', s2))})",
    "md:## 1. Run cNMF for several k\nThe 5K panel is already a selection of genes, so all panel genes are used (`genes=`). Cells with "
    "fewer than 50 transcripts are flagged in `obs.low_counts` and left out of the fit (they are scored later by projection, like any "
    "other cell). 30 restarts per k on the GPU.",
    "fit1 = s1[~s1.obs.low_counts].copy()\nc = cg.ConsensusNMF('runs', 's1_crop')\nt0 = time.time()\n"
    "ks = c.run(fit1, ks=[6, 8, 10, 12, 14, 16], n_restarts=30, device='auto', genes=list(fit1.var_names))\n"
    "print('%d cells x %d genes, 6 values of k x 30 restarts: factorisation %.1f min on %s, whole step %.1f min'\n"
    "      % (fit1.n_obs, fit1.n_vars, c.meta['factorize']['minutes'], c.meta['factorize']['device'], (time.time() - t0) / 60))\nks",
    "md:## 2. Choose k\nRule used here: the largest k whose stability is still >= 0.8 (stable programs, as many as the data support). "
    "Reconstruction error always falls with k, so it is shown in the table but not used.",
    "ok = ks[ks.stability >= 0.8]\nk = int(ok.k.max()) if len(ok) else int(ks.loc[ks.stability.idxmax(), 'k'])\nprint('chosen k =', k)\n"
    "fig, ax = plt.subplots(figsize=(5, 3)); ax.plot(ks.k, ks.stability, 'o-', color='#2a78d6'); ax.axhline(0.8, ls='--', color='grey')\n"
    "ax.set_xlabel('k'); ax.set_ylabel('stability'); ax.spines[['top', 'right']].set_visible(False); plt.tight_layout()",
    "md:## 3. The programs, by their genes\nPrograms are named by id and top genes only; what they mean is a later, separate step. The "
    "table also gives each program's mean usage and its mean usage in acinar-rich cells (acinar enzyme and transcription-factor genes "
    ">= 10 % of the cell's counts) and in the other cells.",
    "prog = c.consensus(k)\nnames = prog.names()\nrich = (fit1.obs.acinar_fraction >= 0.1).loc[prog.usage.index].values\n"
    "tab = pd.DataFrame({'top genes': prog.top_genes(8).apply(' '.join), 'mean usage': prog.usage.mean().round(3),\n"
    "                    'in acinar-rich cells': prog.usage[rich].mean().round(3), 'in other cells': prog.usage[~rich].mean().round(3)})\n"
    "pd.set_option('display.max_colwidth', 90); tab.sort_values('mean usage', ascending=False)",
    "md:## 4. Where the programs are used\nUsage (share of each cell's expression) of every program on the crop.",
    "from matplotlib.colors import LinearSegmentedColormap\ncmap = LinearSegmentedColormap.from_list('usage', ['#e6e9ee', '#8fb8ea', '#2a78d6', '#0b2e5c'])\n"
    "def maps(usage, xy, title, programs=None, ncol=4, save=None):\n    order = list(programs) if programs is not None else list(usage.mean().sort_values(ascending=False).index)\n"
    "    nr = int(np.ceil(len(order) / ncol)); w = xy[:, 0].max() / 1000; h = xy[:, 1].max() / 1000\n"
    "    fig, axs = plt.subplots(nr, ncol, figsize=(3.4 * ncol, (3.4 * h / w + 0.35) * nr + 0.4), squeeze=False)\n"
    "    for ax in axs.ravel(): ax.axis('off')\n    for ax, p in zip(axs.ravel(), order):\n"
    "        u = usage[p].to_numpy(); o = np.argsort(u)                      # cells with high usage are drawn last (on top)\n"
    "        ax.scatter(xy[o, 0], xy[o, 1], c=u[o], s=0.6, lw=0, marker='.', cmap=cmap, vmin=0, vmax=max(np.percentile(u, 99), 1e-6), rasterized=True)\n"
    "        ax.set_title(names[p], fontsize=9); ax.set_aspect('equal'); ax.invert_yaxis()\n"
    "    fig.suptitle(title + '  (usage: grey = 0, dark blue = 99th percentile of the program)', y=1.0, fontsize=10); plt.tight_layout()\n"
    "    if save: fig.savefig(save, dpi=130, bbox_inches='tight', facecolor='white')\n"
    "maps(prog.usage, fit1.obsm['spatial'], 's1 (fitted)')",
    "md:Four programs picked by one marker gene each (the program with the highest score for *Amy2a5*, *Sox9*, *Pecam1*, *Ins1*), saved "
    "for the documentation.",
    "four = [prog.spectra_z[g].idxmax() for g in ['Amy2a5', 'Sox9', 'Pecam1', 'Ins1']]\nmaps(prog.usage, fit1.obsm['spatial'], 's1', programs=four, save='../docs/img/tissue_s1.png')",
    "md:## 5. Score the second section with the same programs (projection)\nThe programs are held fixed and only each new cell's usage is "
    "solved (cNMF's own refit). This keeps program 3 the same program in every sample. `fit_r2` is the share of a cell's (scaled) "
    "expression the programs explain: low values flag cells unlike the training cells (compare cells of similar depth, it rises with "
    "counts).",
    "new = s2[s2.obs.total_counts > 0].copy()\nu2, fit2 = cg.project(c, prog, new)\n"
    "both = pd.DataFrame({'s1 (fitted)': prog.usage.mean(), 's2 (projected)': u2.mean()})\nboth.index = [names[p] for p in both.index]\n"
    "print('fit score, median: s1 %.3f, s2 %.3f' % (cg.project(c, prog, fit1)[1].median(), fit2.median()))\nboth.round(3)",
    "maps(u2, new.obsm['spatial'], 's2 (projected)')",
    "md:## 6. Do the programs come back in the second section?\nProjection always returns a usage, so it cannot show that a program "
    "exists in `s2`. For that, `s2` is fitted on its own at the same k and its programs are matched to those of `s1` (Pearson r of the "
    "gene scores; a program counts as found again when the two are each other's best match with r >= 0.7). Two sections are the "
    "minimum for this check, not a replication study.",
    "fitB = s2[~s2.obs.low_counts].copy()\nc2 = cg.ConsensusNMF('runs', 's2_crop')\nc2.run(fitB, ks=[k], n_restarts=30, device='auto', genes=list(fitB.var_names))\n"
    "prog2 = c2.consensus(k)\nm = cg.match(prog.spectra_z, prog2.spectra_z)\nm['found again'] = m.mutual & (m.r >= 0.7)\n"
    "m.insert(0, 's1 program', m.a.map(names)); m['s2 program'] = m.b.map(prog2.names())\n"
    "print('%d of %d programs of s1 are found again in s2' % (m['found again'].sum(), len(m)))\n"
    "m[['s1 program', 's2 program', 'r', 'found again']].round(3)",
    "md:**Take-home.** One call per step: run over k, choose k from stability, read programs by their genes, map their usage, and score "
    "new samples by projection. Before a program is interpreted, check that it is found again in sections of other animals; with more "
    "animals use `cg.replicate` (half of the animals against the other half).",
]


BRAIN = [
    "md:# cnmfgpu — 4. A public tissue section: Xenium Prime 5K, mouse brain (10x Genomics)\n\n"
    "The same steps as example 3, on data anyone can download: the 10x Genomics dataset *Xenium Prime 5K, fresh frozen mouse brain "
    "hemisphere* (63,173 cells, 5,006 genes, CC BY 4.0). Get it with `bash data/download_mouse_brain.sh` (about 55 MB).\n\n"
    "Steps: read the counts and cell positions, keep the gene probes, fit cNMF over k on the GPU, choose k, read the programs by their "
    "genes and map their usage. This is one section of one animal, so nothing here is replicated.",
    "import time, numpy as np, pandas as pd, matplotlib.pyplot as plt, scanpy as sc\nimport cnmfgpu as cg\n"
    "raw = sc.read_10x_h5('data/mouse_brain/cell_feature_matrix.h5', gex_only=False)\n"
    "adata = raw[:, raw.var.feature_types == 'Gene Expression'].copy()        # drop control probes and codewords\n"
    "cells = pd.read_parquet('data/mouse_brain/cells.parquet').set_index('cell_id'); cells.index = cells.index.astype(str)\n"
    "adata.obsm['spatial'] = cells.loc[adata.obs_names, ['x_centroid', 'y_centroid']].to_numpy()\n"
    "adata.obs['total_counts'] = np.asarray(adata.X.sum(1)).ravel(); adata.obs['low_counts'] = adata.obs.total_counts < 50\n"
    "print(adata.n_obs, 'cells x', adata.n_vars, 'genes; median transcripts', int(adata.obs.total_counts.median()),\n"
    "      '; cells with < 50 transcripts:', int(adata.obs.low_counts.sum()), '(flagged, left out of the fit)')",
    "md:## 1. Run cNMF for several k\nAll panel genes (`genes=`), 30 restarts per k, on the GPU.",
    "fit = adata[~adata.obs.low_counts].copy()\nc = cg.ConsensusNMF('runs', 'mouse_brain')\nt0 = time.time()\n"
    "ks = c.run(fit, ks=[10, 15, 20, 25, 30], n_restarts=30, device='auto', genes=list(fit.var_names))\n"
    "print('%d cells x %d genes, 5 values of k x 30 restarts: factorisation %.1f min on %s, whole step %.1f min'\n"
    "      % (fit.n_obs, c.meta['genes'], c.meta['factorize']['minutes'], c.meta['factorize']['device'], (time.time() - t0) / 60))\nks",
    "md:## 2. Choose k\nThe largest k whose stability is still >= 0.8.",
    "ok = ks[ks.stability >= 0.8]\nk = int(ok.k.max()) if len(ok) else int(ks.loc[ks.stability.idxmax(), 'k'])\nprint('chosen k =', k)\n"
    "fig, ax = plt.subplots(figsize=(5, 3)); ax.plot(ks.k, ks.stability, 'o-', color='#2a78d6'); ax.axhline(0.8, ls='--', color='grey')\n"
    "ax.set_xlabel('k'); ax.set_ylabel('stability'); ax.spines[['top', 'right']].set_visible(False); plt.tight_layout()",
    "md:## 3. The programs, by their genes\nPrograms are named by id and top genes only.",
    "prog = c.consensus(k)\nnames = prog.names()\n"
    "tab = pd.DataFrame({'top genes': prog.top_genes(8).apply(' '.join), 'mean usage': prog.usage.mean().round(3),\n"
    "                    'cells with usage >= 0.25': (prog.usage >= 0.25).sum()})\n"
    "pd.set_option('display.max_colwidth', 90); tab.sort_values('mean usage', ascending=False)",
    "md:## 4. Where the programs are used\nUsage (share of each cell's expression) of every program on the section.",
    "from matplotlib.colors import LinearSegmentedColormap\ncmap = LinearSegmentedColormap.from_list('usage', ['#e6e9ee', '#8fb8ea', '#2a78d6', '#0b2e5c'])\n"
    "def maps(usage, xy, title, programs=None, ncol=4, save=None):\n    order = list(programs) if programs is not None else list(usage.mean().sort_values(ascending=False).index)\n"
    "    nr = int(np.ceil(len(order) / ncol)); w = np.ptp(xy[:, 0]) / 1000; h = np.ptp(xy[:, 1]) / 1000\n"
    "    fig, axs = plt.subplots(nr, ncol, figsize=(3.4 * ncol, (3.4 * h / w + 0.35) * nr + 0.4), squeeze=False)\n"
    "    for ax in axs.ravel(): ax.axis('off')\n    for ax, p in zip(axs.ravel(), order):\n"
    "        u = usage[p].to_numpy(); o = np.argsort(u)                      # cells with high usage are drawn last (on top)\n"
    "        ax.scatter(xy[o, 0], xy[o, 1], c=u[o], s=1.2, lw=0, marker='.', cmap=cmap, vmin=0, vmax=max(np.percentile(u, 99), 1e-6), rasterized=True)\n"
    "        ax.set_title(names[p], fontsize=9); ax.set_aspect('equal'); ax.invert_yaxis()\n"
    "    fig.suptitle(title + '  (usage: grey = 0, dark blue = 99th percentile of the program)', y=1.0, fontsize=10); plt.tight_layout()\n"
    "    if save: fig.savefig(save, dpi=130, bbox_inches='tight', facecolor='white')\n"
    "maps(prog.usage, fit.obsm['spatial'], 'mouse brain hemisphere')",
    "md:Four programs picked by one marker gene each (the program with the highest score for *Slc17a7* (excitatory neurons), *Gad1* "
    "(inhibitory neurons), *Mog* (oligodendrocytes) and *Gja1* (astrocytes)), saved for the documentation.",
    "four = list(dict.fromkeys(prog.spectra_z[g].idxmax() for g in ['Slc17a7', 'Gad1', 'Mog', 'Gja1']))\n"
    "print([names[p] for p in four])\nmaps(prog.usage, fit.obsm['spatial'], 'mouse brain', programs=four, save='../docs/img/tissue_mouse_brain.png')",
    "md:**Take-home.** A k scan on a 63,000-cell section with the full 5K panel runs in minutes on a laptop GPU, and the programs can be "
    "read as brain regions and cell types from their top genes and maps. One section cannot show that a program is reproducible; for "
    "that, fit a second section and match the programs (example 3).",
]


def build(fn, cells, execute=False):
    p = os.path.join(HERE, fn)
    nbf.write(nb(cells), p)
    print("wrote", p)
    if execute:
        subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=7200", "--ExecutePreprocessor.kernel_name=cnmfgpu", p], cwd=HERE, check=True)
        n = nbf.read(p, as_version=4)                                       # drop warnings (they print local paths)
        for c in n.cells:
            if c.cell_type == "code":
                c.outputs = [o for o in c.outputs if not (o.get("output_type") == "stream" and o.get("name") == "stderr")]
        nbf.write(n, p)
        print("executed", p)


if __name__ == "__main__":
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    for fn, cells in (("01_simulated.ipynb", SIM), ("02_states_within_cell_types.ipynb", STATES),
                      ("03_tissue_section.ipynb", TISSUE),
                      ("04_public_xenium_mouse_brain.ipynb", BRAIN)):
        if not only or any(o in fn for o in only):
            build(fn, cells, "--execute" in sys.argv)
