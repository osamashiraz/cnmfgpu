"""
ConsensusNMF: cNMF (Kotliar et al., eLife 2019; package `cnmf`) with a choice of factorisation engine.

prepare / combine / consensus are cNMF's own code, so outputs are cNMF outputs; only the restarts change:
  device='auto' (default) -> GPU if available (CUDA, then Apple MPS), else CPU — batched PyTorch HALS (engine.py);
  device='cuda' | 'mps' | 'cpu' -> that PyTorch device;
  device='sklearn' -> cNMF's original CPU factorisation (scikit-learn), optionally over `workers` processes.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import engine


@dataclass
class Programs:
    """Consensus programs at one k. usage: cells x programs (each row sums to 1); usage_raw: refitted usage; spectra_z: programs x
    genes (cNMF gene_spectra_score, specificity-weighted, use for top genes); spectra_tpm: programs x genes (TPM units)."""
    k: int
    density_threshold: float
    usage: pd.DataFrame
    usage_raw: pd.DataFrame
    spectra_z: pd.DataFrame
    spectra_tpm: pd.DataFrame
    meta: dict = field(default_factory=dict)

    def top_genes(self, n: int = 20) -> pd.DataFrame:
        """Top n genes per program by Z-score spectrum (columns = programs)."""
        return pd.DataFrame({p: self.spectra_z.loc[p].sort_values(ascending=False).index[:n].tolist() for p in self.spectra_z.index})

    def names(self, n_genes: int = 2) -> dict:
        """Program id -> 'P<id> gene1 gene2' (no interpretation)."""
        return {p: f"P{p} " + " ".join(self.spectra_z.loc[p].sort_values(ascending=False).index[:n_genes]) for p in self.spectra_z.index}


class ConsensusNMF:
    """Run cNMF with the GPU (default) or CPU engine.

    >>> c = ConsensusNMF("out", "pbmc")
    >>> c.prepare(adata, ks=[5, 7, 9], n_restarts=30)
    >>> c.factorize(device="auto")        # or "cpu", "sklearn"
    >>> c.combine()
    >>> c.k_selection()                   # stability / error per k
    >>> prog = c.consensus(7)
    """

    def __init__(self, output_dir: str, name: str):
        from cnmf import cNMF
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir, self.name = output_dir, name
        self.obj = cNMF(output_dir=output_dir, name=name)
        self._meta_fn = os.path.join(output_dir, name, f"{name}.cnmfgpu.json")
        self.meta = json.load(open(self._meta_fn)) if os.path.exists(self._meta_fn) else {}

    # ---- prepare ---------------------------------------------------------------------------------------------------------
    def prepare(self, adata, ks, n_restarts: int = 30, seed: int = 14, genes=None, n_hvg: int = 2000, layer=None):
        """adata: AnnData of RAW counts (cells x genes; or `layer`). genes: list of genes to factorise (default: cNMF's
        over-dispersed genes, n_hvg of them). Genes without counts are dropped."""
        import anndata as ad
        import scipy.sparse as sp
        X = adata.layers[layer] if layer else adata.X
        X = sp.csr_matrix(X)
        if X.data.size and (X.data < 0).any():
            raise ValueError("counts must be non-negative raw counts")
        keep_cells = np.asarray(X.sum(axis=1)).ravel() > 0
        keep_genes = np.asarray(X[keep_cells].sum(axis=0)).ravel() > 0      # all-zero genes have zero variance: cNMF's usage refit
        A = ad.AnnData(X=X[keep_cells][:, keep_genes], obs=pd.DataFrame(index=adata.obs_names[keep_cells]),   # then returns NaN
                       var=pd.DataFrame(index=adata.var_names[keep_genes]))
        n_hvg = int(min(n_hvg, A.n_vars))
        d = os.path.join(self.output_dir, self.name)
        os.makedirs(d, exist_ok=True)
        if genes is None:                                                   # cNMF's own over-dispersed genes (same call as its prepare)
            from cnmf.cnmf import compute_tpm, get_highvar_genes_sparse
            stats, _ = get_highvar_genes_sparse(sp.csr_matrix(compute_tpm(A).X), numgenes=n_hvg)
            genes = list(A.var_names[stats.high_var.values])
        else:
            present = set(A.var_names)
            genes = [g for g in genes if g in present]
        # cells without counts in the chosen genes cannot be normalised (cNMF stops): drop them, they are reported in meta
        has = np.asarray(A[:, genes].X.sum(axis=1)).ravel() > 0
        A = A[has].copy()
        counts_fn = os.path.join(d, f"{self.name}.input_counts.h5ad")
        A.write_h5ad(counts_fn)
        genes_fn = os.path.join(d, f"{self.name}.genes.txt")
        open(genes_fn, "w").write("\n".join(genes))
        self.obj.prepare(counts_fn=counts_fn, components=list(ks), n_iter=n_restarts, seed=seed, num_highvar_genes=n_hvg,
                         genes_file=genes_fn)
        self.meta = {"ks": [int(k) for k in ks], "n_restarts": n_restarts, "seed": seed, "cells": int(A.n_obs), "genes": len(genes),
                     "dropped_cells_without_counts": int((~keep_cells).sum()), "dropped_genes_without_counts": int((~keep_genes).sum()),
                     "dropped_cells_without_counts_in_genes": int((~has).sum())}
        self._save_meta()
        return self

    def _save_meta(self):
        json.dump(self.meta, open(self._meta_fn, "w"), indent=1)

    # ---- factorize ------------------------------------------------------------------------------------------------------
    def factorize(self, device: str = "auto", tol=None, max_iter: int = 1000, workers: int = 1, dtype: str = "float32"):
        """Run all restarts at every k. device: 'auto' | 'cuda' | 'mps' | 'cpu' (PyTorch engine) or 'sklearn' (cNMF's own).
        tol: convergence tolerance; None = 1e-6 for the PyTorch engine and cNMF's own default (1e-4) for 'sklearn', so classic cNMF is
        reproduced exactly. The two engines measure different things (PyTorch: relative fall of the objective over 10 iterations;
        scikit-learn: projected-gradient violation relative to the start), so the same number is not the same stopping point."""
        import time
        from cnmf.cnmf import load_df_from_npz
        t0 = time.time()
        if device == "sklearn":
            if tol is not None:                                             # override cNMF's run parameter (its yaml)
                import yaml
                fn = self.obj.paths["nmf_run_parameters"]
                prm = yaml.safe_load(open(fn))
                prm["tol"] = float(tol)
                yaml.safe_dump(prm, open(fn, "w"))
            if workers > 1:
                self.obj.factorize_multi_process(workers)
            else:
                self.obj.factorize(worker_i=0, total_workers=1)
            reports = {"engine": "sklearn", "workers": workers}
        else:
            import anndata as ad
            Xn = ad.read_h5ad(self.obj.paths["normalized_counts"])
            genes = np.asarray(Xn.var_names)
            params = load_df_from_npz(self.obj.paths["nmf_replicate_parameters"])
            reports = {}
            tol = 1e-6 if tol is None else tol
            for k, g in params.groupby("n_components"):
                g = g.sort_values("iter")
                H, rep = engine.fit_restarts(Xn.X, int(k), g.nmf_seed.to_numpy(), device=device, tol=tol, max_iter=max_iter, dtype=dtype)
                for r, it in enumerate(g["iter"].to_numpy()):
                    np.savez_compressed(self.obj.paths["iter_spectra"] % (int(k), int(it)), data=H[r], index=np.arange(1, int(k) + 1), columns=genes)
                reports[int(k)] = {kk: v for kk, v in rep.items() if kk not in ("iterations_per_restart", "relative_error")}
                reports[int(k)]["iterations_median"] = float(np.median(rep["iterations_per_restart"]))
        self.meta["factorize"] = {"device": device if device == "sklearn" else engine.pick_device(device), "tol": 1e-4 if tol is None else tol,
                                  "minutes": round((time.time() - t0) / 60, 3), "per_k": reports}
        self._save_meta()
        return self

    def combine(self):
        self.obj.combine(skip_missing_files=False)
        return self

    # ---- choose k ---------------------------------------------------------------------------------------------------------
    def k_selection(self, plot: bool = False) -> pd.DataFrame:
        """Stability (silhouette of restart spectra) and reconstruction error per k (cNMF's k selection)."""
        from cnmf.cnmf import load_df_from_npz
        if os.path.exists(self.obj.paths["normalized_counts"]) or not os.path.exists(self.obj.paths["k_selection_stats"]):
            self.obj.k_selection_plot(close_fig=not plot)                   # else: reuse the saved table (intermediates removed)
        return load_df_from_npz(self.obj.paths["k_selection_stats"]).rename(columns={"silhouette": "stability"})

    # ---- consensus -----------------------------------------------------------------------------------------------------
    def local_density(self, k: int) -> pd.Series:
        """cNMF's local density of each restart spectrum at k (mean distance to its 0.3 x restarts nearest neighbours)."""
        from cnmf.cnmf import load_df_from_npz
        from sklearn.metrics.pairwise import euclidean_distances
        m = load_df_from_npz(self.obj.paths["merged_spectra"] % k)
        n_nb = int(0.3 * m.shape[0] / k)
        l2 = (m.T / np.sqrt((m ** 2).sum(axis=1))).T.to_numpy()
        d = np.sort(euclidean_distances(l2), axis=1)[:, 1:n_nb + 1]
        return pd.Series(d.mean(axis=1), index=m.index)

    def density_threshold(self, k: int, rule="auto") -> float:
        """'auto': histogram rule — the first run of >= 2 empty bins (width 0.02) above the mode, followed by more spectra (an outlier
        tail separated by a gap); otherwise cNMF's default 0.5. A float in (0, 1) passed as rule=('fraction', f) removes that share
        of restarts instead (useful to compare runs with different numbers of restarts)."""
        ld = self.local_density(k)
        if isinstance(rule, tuple) and rule[0] == "fraction":
            return round(float(np.quantile(ld, 1 - rule[1])), 4)
        v = ld.to_numpy()
        edges = np.arange(0, max(1.0, v.max() + 0.02), 0.02)
        h, _ = np.histogram(v, bins=edges)
        i = int(np.argmax(h))
        while i < len(h):
            if h[i] == 0:
                j = i
                while j < len(h) and h[j] == 0:
                    j += 1
                if j - i >= 2 and j < len(h) and h[j:].sum() > 0:
                    return round(float(edges[i]), 3)
                i = j
            else:
                i += 1
        return 0.5

    def consensus(self, k: int, density_threshold="auto", show_clustering: bool = False) -> Programs:
        """Consensus programs at k. density_threshold: float, 'auto' (histogram rule) or ('fraction', f)."""
        if isinstance(density_threshold, (int, float, np.integer, np.floating)) and not isinstance(density_threshold, bool):
            dt = float(density_threshold)                                   # a number is used as given (2 = cNMF's "no filter")
        else:
            dt = self.density_threshold(k, density_threshold)
        self.obj.consensus(k, density_threshold=dt, show_clustering=show_clustering, close_clustergram_fig=True)
        return self.load(k, dt)

    def saved_consensus(self, k: int):
        """Programs of an existing consensus at k (the first density threshold found on disk), or None."""
        import glob
        f = sorted(glob.glob(os.path.join(self.output_dir, self.name, f"{self.name}.gene_spectra_score.k_{k}.dt_*.txt")))
        if not f:
            return None
        return self.load(k, float(f[0].split(".dt_")[1].replace(".txt", "").replace("_", ".")))

    def load(self, k: int, density_threshold: float) -> Programs:
        s = str(density_threshold).replace(".", "_")
        p = {key: self.obj.paths[key] % (k, s) for key in ("gene_spectra_score__txt", "gene_spectra_tpm__txt", "consensus_usages__txt")}
        z = pd.read_csv(p["gene_spectra_score__txt"], sep="\t", index_col=0)
        t = pd.read_csv(p["gene_spectra_tpm__txt"], sep="\t", index_col=0)
        u = pd.read_csv(p["consensus_usages__txt"], sep="\t", index_col=0)
        z.index, t.index, u.columns = z.index.astype(int), t.index.astype(int), u.columns.astype(int)
        un = u.div(u.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        return Programs(k=k, density_threshold=density_threshold, usage=un, usage_raw=u, spectra_z=z, spectra_tpm=t,
                        meta={"run": os.path.join(self.output_dir, self.name), **self.meta})

    # ---- one call --------------------------------------------------------------------------------------------------------
    def run(self, adata, ks, n_restarts: int = 30, device: str = "auto", seed: int = 14, genes=None, n_hvg: int = 2000,
            tol=None, workers: int = 1, layer=None):
        """prepare + factorize + combine; returns the k-selection table."""
        self.prepare(adata, ks, n_restarts=n_restarts, seed=seed, genes=genes, n_hvg=n_hvg, layer=layer)
        self.factorize(device=device, tol=tol, workers=workers)
        self.combine()
        return self.k_selection()
