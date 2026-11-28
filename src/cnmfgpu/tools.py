"""
Projection of programs onto new cells, program matching, half-vs-half replication, and a simulator with known programs.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import scipy.sparse as sp


# ---- projection ----------------------------------------------------------------------------------------------------------------
def project(run, programs, adata, layer=None):
    """Usage of new cells (RAW counts, same gene names) with the programs held fixed — the same refit cNMF uses for its own cells
    (TPM over the run's input genes, the run's gene SDs, consensus TPM spectra) — plus a per-cell fit score.

    run: the ConsensusNMF the programs came from; programs: its Programs. Returns (usage cells x programs, rows sum to 1;
    fit_r2 per cell = share of the cell's scaled expression the programs explain; relative only — it rises with sequencing depth, so
    compare cells of similar depth)."""
    import scanpy as sc
    from cnmf.cnmf import load_df_from_npz
    o = run.obj
    st = load_df_from_npz(o.paths["tpm_stats"])
    genes = open(o.paths["nmf_genes_list"]).read().split("\n")             # the run's factorisation genes
    genes = [g for g in genes if g]
    import anndata as ad
    counts_fn = os.path.join(run.output_dir, run.name, f"{run.name}.input_counts.h5ad")
    # the run's input genes (TPM is computed over all of them); its TPM stats keep the same list if the counts file was deleted
    ref_genes = ad.read_h5ad(counts_fn, backed="r").var_names if os.path.exists(counts_fn) else st.index
    X = adata.layers[layer] if layer else adata.X
    B = ad.AnnData(X=sp.csr_matrix(X), var=pd.DataFrame(index=adata.var_names)).copy()
    missing = [g for g in ref_genes if g not in B.var_names]
    if missing:
        B = ad.concat([B, ad.AnnData(X=sp.csr_matrix((B.n_obs, len(missing))), var=pd.DataFrame(index=missing))], axis=1)
    B = B[:, list(ref_genes)].copy()
    tpm = sp.csr_matrix(sc.pp.normalize_total(B, target_sum=1e6, inplace=False)["X"])
    n_ref = run.meta.get("cells")
    if not n_ref:
        raise ValueError("the run has no saved meta (cells); project() needs the ConsensusNMF that was prepared and fitted")
    sd = st.loc[genes, "__std"].to_numpy() * np.sqrt(n_ref / (n_ref - 1))
    Xs = tpm[:, B.var_names.get_indexer(genes)].multiply(1 / sd).tocsr()
    spec = programs.spectra_tpm.loc[:, genes].div(st.loc[genes, "__std"], axis=1)
    U = np.asarray(o.refit_usage(Xs, spec), dtype=np.float64)
    Hm = spec.to_numpy(np.float64)
    xx = np.asarray(Xs.multiply(Xs).sum(axis=1)).ravel()
    resid = xx - 2 * (U * np.asarray(Xs @ Hm.T)).sum(axis=1) + np.einsum("ij,jk,ik->i", U, Hm @ Hm.T, U)
    r2 = np.where(xx > 0, 1 - np.clip(resid, 0, None) / np.where(xx > 0, xx, 1), np.nan)
    Ud = pd.DataFrame(U, index=adata.obs_names, columns=programs.spectra_tpm.index)
    return Ud.div(Ud.sum(axis=1).replace(0, np.nan), axis=0).fillna(0), pd.Series(r2, index=adata.obs_names, name="fit_r2")


# ---- matching ----------------------------------------------------------------------------------------------------------------
def corr_rows(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Pearson r between every row of a and every row of b over their shared columns."""
    g = a.columns.intersection(b.columns)
    x, y = a[g].to_numpy(float), b[g].to_numpy(float)
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
    y = (y - y.mean(1, keepdims=True)) / (y.std(1, keepdims=True) + 1e-12)
    return pd.DataFrame(x @ y.T / len(g), index=a.index, columns=b.index)


def match(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Mutual best matches between the rows (programs) of two spectra tables: a_program, b_program, r, mutual."""
    C = corr_rows(a, b)
    ab, ba = C.idxmax(axis=1), C.idxmax(axis=0)
    return pd.DataFrame([{"a": i, "b": ab[i], "r": float(C.loc[i, ab[i]]), "mutual": bool(ba[ab[i]] == i)} for i in C.index])


# ---- replication across groups (e.g. animals, donors) -------------------------------------------------------------------------
def replicate(adata, groupby: str, k: int, reference, out_dir: str, n_splits: int = 10, n_restarts: int = 30, device: str = "auto",
              seed: int = 0, genes=None, n_hvg: int = 2000, min_r: float = 0.7, min_frac: float = 0.8):
    """Half-vs-half replication: split the groups (e.g. mice / donors) into two random halves n_splits times, fit each half at k,
    and call a reference program replicated when the two halves' programs matched to it are each other's best match with
    r >= min_r (Z-score spectra) in >= min_frac of splits. reference: Programs of the full data. Returns a per-program table."""
    from .core import ConsensusNMF
    rng = np.random.default_rng(seed)
    grp = adata.obs[groupby].astype(str)
    ug = np.array(sorted(grp.unique()))
    rows = []
    for s in range(n_splits):
        perm = rng.permutation(ug)
        halves = {"h0": set(perm[: len(ug) // 2]), "h1": set(perm[len(ug) // 2:])}
        Z = {}
        for h, gs in halves.items():
            sub = adata[grp.isin(gs).to_numpy()].copy()
            c = ConsensusNMF(out_dir, f"split{s:02d}_{h}")
            c.prepare(sub, [k], n_restarts=n_restarts, seed=seed + s, genes=genes, n_hvg=n_hvg)
            c.factorize(device=device)
            c.combine()
            Z[h] = c.consensus(k).spectra_z
        C0, C1, C01 = corr_rows(reference.spectra_z, Z["h0"]), corr_rows(reference.spectra_z, Z["h1"]), corr_rows(Z["h0"], Z["h1"])
        for p in reference.spectra_z.index:
            a, b = C0.loc[p].idxmax(), C1.loc[p].idxmax()
            mutual = C01.loc[a].idxmax() == b and C01[b].idxmax() == a
            rows.append({"split": s, "program": p, "r_half_vs_half": float(C01.loc[a, b]), "matched": bool(mutual and C01.loc[a, b] >= min_r)})
    R = pd.DataFrame(rows)
    T = R.groupby("program").agg(frac_matched=("matched", "mean"), median_r=("r_half_vs_half", "median"))
    T["replicated"] = T.frac_matched >= min_frac
    return T


# ---- simulator -----------------------------------------------------------------------------------------------------------------
def simulate(n_cells: int = 3000, n_genes: int = 1000, n_identity: int = 4, n_activity: int = 2, genes_per_program: int = 40,
             activity_fraction: float = 0.3, mean_counts: float = 1500, seed: int = 0):
    """Counts from known programs (in the spirit of the cNMF paper's simulation): every cell has one identity program and, with
    probability activity_fraction, one activity program used at 10-50 %. Each program raises its own genes_per_program genes
    (log-normal fold changes) over a shared baseline. Returns AnnData (raw counts) with obs 'identity', 'activity', true usage in
    obsm['true_usage'] and true gene profiles in uns['true_spectra'] (programs x genes)."""
    import anndata as ad
    rng = np.random.default_rng(seed)
    K = n_identity + n_activity
    base = rng.gamma(0.6, 1.0, n_genes)
    prof = np.tile(base, (K, 1))
    genes_of = [rng.choice(n_genes, genes_per_program, replace=False) for _ in range(K)]
    for p, g in enumerate(genes_of):
        prof[p, g] *= rng.lognormal(1.5, 0.5, len(g))
    prof = prof / prof.sum(axis=1, keepdims=True)
    ident = rng.integers(0, n_identity, n_cells)
    act = np.where(rng.random(n_cells) < activity_fraction, rng.integers(0, n_activity, n_cells), -1)
    U = np.zeros((n_cells, K))
    U[np.arange(n_cells), ident] = 1.0
    has = act >= 0
    a_use = rng.uniform(0.1, 0.5, has.sum())
    U[has] *= (1 - a_use)[:, None]
    U[np.flatnonzero(has), n_identity + act[has]] = a_use
    lib = rng.lognormal(np.log(mean_counts), 0.4, n_cells)
    rates = (U @ prof) * lib[:, None]
    counts = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    names = [f"identity_{i + 1}" for i in range(n_identity)] + [f"activity_{i + 1}" for i in range(n_activity)]
    A = ad.AnnData(X=counts, obs=pd.DataFrame({"identity": [names[i] for i in ident],
                                               "activity": [names[n_identity + a] if a >= 0 else "none" for a in act]},
                                              index=[f"cell{i}" for i in range(n_cells)]),
                   var=pd.DataFrame(index=[f"gene{j}" for j in range(n_genes)]))
    A.obsm["true_usage"] = U
    A.uns["true_spectra"] = pd.DataFrame(prof, index=names, columns=A.var_names)
    A.uns["program_names"] = names
    return A


# ---- states inside one cell type / cluster: checks ------------------------------------------------------------------------------
def state_checks(programs, adata, groupby: str, group, sample_key=None, out_dir=None, n_top: int = 50, high_usage: float = 0.25,
                 min_cells_per_sample: int = 200, n_restarts: int = 30, device: str = "auto", seed: int = 14, genes=None,
                 n_hvg: int = 2000, min_r: float = 0.7, layer=None) -> pd.DataFrame:
    """Checks for programs fitted INSIDE one group of cells (adata.obs[groupby] == group), to separate candidate cell states from
    the usual artefacts. One row per program:

      mean_usage, cells_high      mean usage; cells with usage >= high_usage
      r_log_counts                Pearson r of usage with log total counts of the cell (depth / quality axis)
      top_sample, top_sample_share, top_sample_expected   (sample_key) the sample giving most high-usage cells, its share of them,
                                  and its share of all cells of the group
      samples_found / samples_tested   (sample_key and out_dir) samples with >= min_cells_per_sample cells are fitted alone at every
                                  k from 2 to the programs' k (one sample supports fewer programs than all samples together);
                                  found = a mutual best match with Z-spectra r >= min_r at any of these k
      samples_found_same_k        the stricter count: found at exactly the programs' k
      other_group, other_group_frac    the other group in which most of the program's top genes are > 2x higher (mean share of
                                  counts) than in this group, and that fraction of the n_top genes: contamination candidates
                                  (ambient RNA, doublets, segmentation bleed, misassigned cells)
      flags                       'rare', 'depth', 'one sample', 'other cell type: <group>', 'not replicated' (found in < 2 of
                                  >= 2 tested samples), 'replication untested' (< 2 samples could be fitted); '' = candidate state

    programs: Programs fitted on the cells of `group`; adata: the WHOLE dataset (raw counts), so other groups can be compared."""
    from .core import ConsensusNMF
    X = sp.csr_matrix(adata.layers[layer] if layer else adata.X)
    lab = adata.obs[groupby].astype(str).to_numpy()
    group = str(group)
    tot = pd.Series(np.asarray(X.sum(axis=1)).ravel(), index=adata.obs_names)
    u = programs.usage
    u = u.loc[u.index.intersection(adata.obs_names[lab == group])]
    share = {}                                                              # mean share of counts per gene, per group
    for g in np.unique(lab):
        s = np.asarray(X[lab == g].sum(axis=0)).ravel()
        share[g] = s / max(s.sum(), 1)
    share = pd.DataFrame(share, index=adata.var_names)
    others = [g for g in share.columns if g != group]
    T = pd.DataFrame(index=u.columns)
    T["top_genes"] = [" ".join(programs.spectra_z.loc[p].sort_values(ascending=False).index[:8]) for p in u.columns]
    T["mean_usage"] = u.mean().round(4)
    T["cells_high"] = (u >= high_usage).sum()
    T["r_log_counts"] = [float(np.corrcoef(np.log(tot.loc[u.index]), u[p])[0, 1]) for p in u.columns]
    if others:
        best, frac = [], []
        for p in u.columns:
            top = [g for g in programs.spectra_z.loc[p].sort_values(ascending=False).index[:n_top] if g in share.index]
            f = (share.loc[top, others].gt(2 * share.loc[top, group], axis=0)).mean()
            best.append(f.idxmax()), frac.append(float(f.max()))
        T["other_group"], T["other_group_frac"] = best, np.round(frac, 2)
    if sample_key is not None:
        smp = adata.obs[sample_key].astype(str).loc[u.index]
        base = smp.value_counts(normalize=True)
        top_s, top_f = [], []
        for p in u.columns:
            v = smp[u[p] >= high_usage].value_counts(normalize=True)
            top_s.append(v.index[0] if len(v) else ""), top_f.append(float(v.iloc[0]) if len(v) else np.nan)
        T["top_sample"], T["top_sample_share"] = top_s, np.round(top_f, 2)
        T["top_sample_expected"] = [round(float(base.get(s, np.nan)), 2) for s in top_s]
        if out_dir is not None:
            found, found_k = pd.Series(0, index=u.columns), pd.Series(0, index=u.columns)
            tested = 0
            ks = list(range(2, programs.k + 1))
            for s in sorted(smp.unique()):
                cells = smp.index[smp == s]
                if len(cells) < min_cells_per_sample:
                    continue
                c = ConsensusNMF(out_dir, f"sample_{s}")
                c.prepare(adata[cells].copy(), ks, n_restarts=n_restarts, seed=seed, genes=genes, n_hvg=n_hvg, layer=layer)
                c.factorize(device=device)
                c.combine()
                any_k = pd.Series(False, index=u.columns)
                for k in ks:
                    m = match(programs.spectra_z, c.consensus(k).spectra_z).set_index("a")
                    ok = m.mutual & (m.r >= min_r)
                    any_k |= ok
                    if k == programs.k:
                        found_k += ok.astype(int)
                found += any_k.astype(int)
                tested += 1
            T["samples_found"], T["samples_found_same_k"], T["samples_tested"] = found, found_k, tested
    flags = []
    for p in T.index:
        f = []
        if T.loc[p, "cells_high"] < max(20, 0.01 * len(u)):
            f.append("rare")
        if abs(T.loc[p, "r_log_counts"]) >= 0.3:
            f.append("depth")
        if "other_group_frac" in T and T.loc[p, "other_group_frac"] >= 0.5:
            f.append(f"other cell type: {T.loc[p, 'other_group']}")
        if "top_sample_share" in T and T.loc[p, "top_sample_share"] >= 0.8 and T.loc[p, "top_sample_share"] >= 1.5 * T.loc[p, "top_sample_expected"]:
            f.append("one sample")
        if "samples_found" in T and T.loc[p, "samples_tested"] >= 2 and T.loc[p, "samples_found"] < 2:
            f.append("not replicated")
        if "samples_found" in T and T.loc[p, "samples_tested"] < 2:
            f.append("replication untested")
        flags.append(", ".join(f))
    T["flags"] = flags
    T["r_log_counts"] = T["r_log_counts"].round(2)
    T.index.name = "program"
    return T
