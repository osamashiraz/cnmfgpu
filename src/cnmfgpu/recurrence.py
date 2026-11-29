"""
Shared and private programs across samples.

In disease, some programs are shared by many patients or animals (cell cycle, hypoxia, a lineage state) and some belong to one
sample only (a clone with its own genomic change, or an artefact of that library). A pooled fit mixes the two. Here NMF is fitted
inside each sample (`fit_per_sample`), programs that come back in several samples are grouped and tested against chance
(`recurrence`), and the programs of one sample that have no partner are checked for robustness (`private_checks`): do they
return with other random starts and in halves of the cells, are they depth, sex or quality genes, and, when their genes are
neighbours on a chromosome, is the whole region raised in a subset of that sample's own cells and nowhere else.

All of it reads expression only. A program that passes is a candidate, to be confirmed with a copy-number method or DNA.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .blocks import gene_blocks, region_genes, region_scores
from .tools import corr_rows

# gene classes that usually mark sample, quality or handling effects (mouse and human symbols)
ARTEFACT = {
    "sex genes": r"^(Xist|Tsix|Uty|Ddx3y|Eif2s3y|Kdm5d|XIST|TSIX|UTY|DDX3Y|EIF1AY|KDM5D|RPS4Y1|ZFY|USP9Y)$",
    "mitochondrial": r"^(mt-|MT-)",
    "ribosomal": r"^(Rp[sl]\d|RP[SL]\d|Rplp|RPLP|Rpsa|RPSA)",
    "heat shock / immediate early": r"^(Hspa1[ab]|Hspb1|Hsph1|Hspe1|Dnajb1|Hsp90aa1|Jun|Junb|Jund|Fos|Fosb|Egr1|Ier2|Atf3|"
                                    r"HSPA1[AB]|HSPB1|HSPH1|HSPE1|DNAJB1|HSP90AA1|JUN|JUNB|JUND|FOS|FOSB|EGR1|IER2|ATF3)$",
    "haemoglobin": r"^(Hb[ab]-|HB[ABDGEZ]\d?$)",
}


def _safe(s) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(s))


def _key(adata, *params) -> str:
    """Short hash of the cells and the fit parameters: a fit is reused only when all of them are the same."""
    h = hashlib.sha1()
    h.update("\x00".join(map(str, adata.obs_names)).encode())
    for p in params:
        h.update(repr(p).encode())
    return h.hexdigest()[:10]


def _choose_k(K: pd.DataFrame, min_stability: float) -> int:
    ok = K[K.stability >= min_stability]
    return int(ok.k.max()) if len(ok) else int(K.loc[K.stability.idxmax(), "k"])


def fit_per_sample(adata, sample_key: str, out_dir: str, ks=(4, 5, 6, 7, 8, 9), min_cells: int = 200, n_restarts: int = 30,
                   device: str = "auto", seed: int = 14, genes=None, n_hvg: int = 2000, min_stability: float = 0.8, layer=None) -> dict:
    """Fit consensus NMF inside every sample. adata: raw counts of the cells of interest (e.g. the malignant cells).
    k per sample = largest k of `ks` with stability >= min_stability (else the most stable). Samples with fewer than min_cells
    cells are skipped. A fit in out_dir is reused only when the cells and every parameter are the same (the run name carries a
    hash of them). k per sample tends to grow with the number of cells, so a large sample can split a program that a small one
    keeps whole. Returns {sample: Programs}."""
    from .core import ConsensusNMF
    grp = adata.obs[sample_key].astype(str)
    out = {}
    for s in sorted(grp.unique()):
        m = (grp == s).to_numpy()
        if m.sum() < min_cells:
            print(f"fit_per_sample: {s} skipped ({int(m.sum())} cells < {min_cells})")
            continue
        sub = adata[m]
        c = ConsensusNMF(out_dir, f"persample_{_safe(s)}_{_key(sub, tuple(ks), n_restarts, seed, genes, n_hvg, layer)}")
        if not c.meta.get("factorize"):
            c.run(sub.copy(), ks=list(ks), n_restarts=n_restarts, device=device, seed=seed, genes=genes, n_hvg=n_hvg, layer=layer)
        k = _choose_k(c.k_selection(), min_stability)
        out[s] = c.saved_consensus(k) or c.consensus(k)
    return out


@dataclass
class Recurrence:
    """programs: one row per program (sample, program, group, samples_in_group, status, top_genes); status is 'shared' (its
    group has programs from >= min_samples samples), 'private' (no partner in another sample) or 'partial' (in between).
    groups: one row per shared group. null: what the same rule gives after shuffling gene names inside each sample."""
    programs: pd.DataFrame
    groups: pd.DataFrame
    null: dict


def _tops(programs, n_top):
    """{sample: Programs | programs x genes table | {name: gene list}} -> {(sample, program): [genes]} and, per sample, the
    genes its programs could have used (the columns of its table; for plain gene lists, None)."""
    tops, fitted = {}, {}
    for s, p in programs.items():
        if hasattr(p, "spectra_z"):
            p = p.spectra_z
        if isinstance(p, pd.DataFrame):
            fitted[str(s)] = list(p.columns)
            for q in p.index:
                tops[(str(s), str(q))] = p.loc[q].sort_values(ascending=False).index[:n_top].tolist()
        else:
            fitted[str(s)] = None
            for q, g in p.items():
                tops[(str(s), str(q))] = list(g)[:n_top]
    return tops, fitted


def _group(sets, samples, jaccard, min_samples):
    n = len(sets)
    if not any(sets):
        raise ValueError("no program has a gene in the gene universe")
    M = np.zeros((n, 1 + max(max(s) for s in sets if s)), dtype=np.float32)
    for i, s in enumerate(sets):
        M[i, list(s)] = 1
    inter = M @ M.T
    size = M.sum(1)
    J = inter / np.maximum(size[:, None] + size[None, :] - inter, 1)
    D = 1 - J
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), t=1 - jaccard, criterion="distance") if n > 1 else np.ones(1, int)
    other = samples[:, None] != samples[None, :]
    n_shared = sum(len(set(samples[lab == c])) >= min_samples for c in set(lab))
    return lab, int(n_shared), int(((J >= jaccard) & other).sum() // 2), float(J[other].max()) if other.any() else 0.0


def recurrence(programs: dict, min_samples: int = 3, jaccard: float = 0.2, n_top: int = 50, gene_means=None, n_null: int = 200,
               n_bins: int = 20, seed: int = 14, individual=None) -> Recurrence:
    """Which per-sample programs are shared, and which are private.

    programs     {sample: Programs} from fit_per_sample (or {sample: programs x genes table}, or {sample: {name: gene list}})
    jaccard      two programs are linked when their top-n_top gene lists overlap at least this much (average linkage)
    min_samples  a group is 'shared' when it has programs from at least this many samples (individuals, if `individual` is given)
    individual   {sample: individual} when several samples come from one patient or animal (two lesions of one mouse): sharing
                 is then counted in individuals, so two lesions of one animal count once
    gene_means   mean expression per gene (Series, e.g. over the fitted cells). With it, the null shuffles gene names among
                 genes of similar expression (n_bins bins), which keeps the fact that top genes tend to be highly expressed.
                 Without it the shuffle is over all genes of the tables, a weaker null.

    Null: in every sample one shuffle of gene names is applied to all of its programs, so each sample keeps its own structure
    and any real correspondence between samples is removed; the rule is applied again, n_null times. Names are shuffled only
    among the genes that sample's fit used (its table's columns), inside bins of similar expression. Gene classes that are
    shared for technical reasons (mitochondrial, ribosomal, sex genes) are not exchangeable with others, so a small p shows more
    overlap than chance, not shared biology. The result's `null` gives
    the number of shared groups in the data and in the shuffles, and p. A shared program is not thereby biology: quality and
    other-cell programs are shared too. Read the genes."""
    tops, fitted = _tops(programs, n_top)
    keys = list(tops)
    ind = {str(k): str(v) for k, v in (individual or {}).items()}
    samples = np.array([ind.get(k[0], k[0]) for k in keys])           # the unit of sharing
    gm = pd.Series(gene_means).dropna() if gene_means is not None else None
    if gm is not None:
        gm = gm[gm > 0]
    allg = sorted({g for v in tops.values() for g in v} | {g for v in fitted.values() if v for g in v} | (set(gm.index) if gm is not None else set()))
    idx = {g: i for i, g in enumerate(allg)}
    sets = [{idx[g] for g in tops[k] if g in idx} for k in keys]
    lab, n_shared, n_pairs, jmax = _group(sets, samples, jaccard, min_samples)
    pools = {}                                                          # per sample: the genes its fit used, binned by expression
    for s in sorted({k[0] for k in keys}):
        uni = fitted.get(s) or sorted({g for k in keys if k[0] == s for g in tops[k]} | (set(gm.index) if gm is not None else set()))
        uni = np.array([idx[g] for g in uni if g in idx])
        if gm is not None:
            e = gm.reindex([allg[i] for i in uni]).fillna(0).to_numpy()
            uni = uni[np.argsort(e, kind="stable")]
            pools[s] = np.array_split(uni, min(n_bins, max(1, len(uni) // 10)))
        else:
            pools[s] = [uni]
    rng = np.random.default_rng(seed)
    nul = []
    for _ in range(n_null):
        new = [None] * len(keys)
        for s, bins in pools.items():
            m = {}
            for b in bins:
                m.update(zip(b.tolist(), rng.permutation(b).tolist()))
            for i in (i for i, k in enumerate(keys) if k[0] == s):
                new[i] = {m.get(j, j) for j in sets[i]}
        nul.append(_group(new, samples, jaccard, min_samples)[1:])
    nul = np.array(nul) if n_null else np.zeros((0, 3))
    rows, groups = [], []
    for c in sorted(set(lab)):
        mem = np.flatnonzero(lab == c)
        ss = sorted(set(samples[mem]))                                  # individuals
        sample_list = sorted({keys[i][0] for i in mem})
        status = "shared" if len(ss) >= min_samples else ("private" if len(ss) == 1 else "partial")
        freq = pd.Series([g for i in mem for g in tops[keys[i]]]).value_counts()
        if status == "shared":
            groups.append({"group": int(c), "programs": len(mem), "samples": len(sample_list), "individuals": len(ss), "sample_list": ", ".join(sample_list),
                           "top_genes": ", ".join(freq.index[:15]), "genes": list(freq.index[:n_top])})
        for i in mem:
            rows.append({"sample": keys[i][0], "program": keys[i][1], "group": int(c), "samples_in_group": len(sample_list),
                         "individuals_in_group": len(ss), "status": status,
                         "top_genes": ", ".join(tops[keys[i]][:8])})
    P = pd.DataFrame(rows).sort_values(["sample", "program"]).reset_index(drop=True)
    G = pd.DataFrame(groups).sort_values("individuals", ascending=False).reset_index(drop=True) if groups else pd.DataFrame(
        columns=["group", "programs", "samples", "individuals", "sample_list", "top_genes", "genes"])
    null = {"shuffles": int(n_null), "expression_matched": gene_means is not None, "within_fitted_genes": all(v for v in fitted.values()), "shared_groups": n_shared,
            "pairs_between_samples_above_cutoff": n_pairs, "largest_jaccard_between_samples": round(jmax, 3)}
    if n_null:
        null.update({"null_shared_groups_mean": round(float(nul[:, 0].mean()), 3), "null_shared_groups_max": int(nul[:, 0].max()),
                     "null_largest_jaccard_max": round(float(nul[:, 2].max()), 3),
                     "p_shared_groups": float((1 + (nul[:, 0] >= n_shared).sum()) / (1 + n_null))})
    return Recurrence(P, G, null)


def _refit(sub, k, name, out_dir, seed, n_restarts, device, genes, n_hvg, layer=None):
    from .core import ConsensusNMF
    c = ConsensusNMF(out_dir, f"{name}_{_key(sub, k, seed, n_restarts, genes, n_hvg, layer)}")
    old = c.saved_consensus(k) if c.meta.get("factorize") else None       # reused only for the same cells and parameters
    if old is not None:
        return old.spectra_z
    c.prepare(sub, [k], n_restarts=n_restarts, seed=seed, genes=genes, n_hvg=n_hvg, layer=layer)
    c.factorize(device=device)
    c.combine()
    return c.consensus(k).spectra_z


def _own_sample(adata, sample_key, sample, flagged, exclude, n_genes=2000, seed=0, layer=None):
    """Share of cells whose expression profile (region genes left out) is closest to their own sample's: flagged cells of
    `sample`, and unflagged control cells of it. Centroids come from a random half of each sample's unflagged cells."""
    import scanpy as sc
    a = adata[:, [g for g in adata.var_names if g not in set(exclude)]].copy()
    if layer is not None:
        a.X = a.layers[layer]
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    X = sp.csr_matrix(a.X)
    mean = np.asarray(X.mean(0)).ravel()
    var = np.asarray(X.multiply(X).mean(0)).ravel() - mean ** 2
    top = np.argsort(-(var / np.maximum(mean, 1e-9)))[:n_genes]
    X = X[:, top].toarray().astype(np.float32)
    grp = a.obs[sample_key].astype(str).to_numpy()
    half = np.random.default_rng(seed).random(len(grp)) < 0.5
    S = sorted(set(grp))
    C = np.vstack([X[(grp == s) & ~flagged & half].mean(0) if ((grp == s) & ~flagged & half).any() else np.zeros(X.shape[1]) for s in S])
    g = X.mean(0)
    C = C - g                                                   # centroids and cells centred the same way

    def unit(M):
        M = M - M.mean(1, keepdims=True)
        return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)

    Cu = unit(C)

    def pct(mask):
        if mask.sum() == 0:
            return np.nan
        best = (unit(X[mask] - g) @ Cu.T).argmax(1)                 # Pearson r with each sample's centroid
        return round(100 * float((np.array(S)[best] == sample).mean()), 1)

    return pct((grp == sample) & flagged), pct((grp == sample) & ~flagged & ~half)


def private_checks(programs, adata, sample_key: str, sample, out_dir: str, gene_pos=None, only=None, shared_with=None, n_seeds: int = 3,
                   n_splits: int = 2, n_restarts: int = 30, device: str = "auto", seed: int = 14, genes=None, n_hvg: int = 2000,
                   min_cells: int = 50, min_r: float = 0.7, high_usage: float = 0.25, n_top: int = 50, fold: float = 3.0,
                   max_depth_r: float = 0.3, min_region_fraction: float = 0.8, min_region_genes: int = 20,
                   own_sample_margin: float = 25.0, min_region_counts: int = 10, gene_classes=None, layer=None) -> pd.DataFrame:
    """Robustness checks for the programs of ONE sample, meant for those that `recurrence` calls private.

    programs   Programs fitted on the cells of `sample` (from fit_per_sample)
    adata      raw counts of all samples' cells of interest; obs[sample_key] names the sample
    gene_pos   gene positions (read_gene_positions); with it, programs made of neighbouring genes get the region checks
    only       program ids to report (default: all programs of the sample)
    gene_classes {name: regex} added to the built-in artefact classes, e.g. marker genes of the non-malignant cell types of the
               tissue ({'acinar': r'^(Ctrb1|Prss2|Cpa1|Cela1)$'}) so that RNA of other cells is flagged; such a class is flagged
               when at least 3 of the top 20 genes match
    shared_with  {program id: [samples]} — samples known to share that program (its group in `recurrence`); they are left out
               of the negative control, so a change that recurs in several samples is not penalised for recurring
    Refits are written to out_dir and reused when the function is called again on the same cells.

    One row per program:
      cells_high, mean_usage     cells with usage >= high_usage; mean usage
      r_log_counts               Pearson r of usage with log total counts (depth / quality)
      seeds_found                in how many of n_seeds refits with other random starts the program returns (mutual best match,
                                 r >= min_r of gene scores)
      halves_found               in how many of n_splits random splits of the cells it is found in both halves (some program
                                 of each half matches it at r >= min_r; a one-to-one match is not required, because with half
                                 the cells a program can merge with a neighbour or split at the same k); at least half the
                                 splits must succeed. The random-start test (seeds_found) stays one-to-one
      gene_class                 'sex genes', 'mitochondrial', 'ribosomal', 'heat shock / immediate early' or 'haemoglobin' when
                                 that class makes up >= 20 % of the top genes (sex genes: >= 2 genes)
      block, chromosome, from_Mb, to_Mb, n_block      (gene_pos) top genes that are neighbours on a chromosome (gene_blocks)
      region_pct_own             (block) % of this sample's cells with the whole region above `fold` x the median
      region_pct_others_max      (block) the largest such % in any other sample (those in shared_with left out): the negative control
      region_genes_raised        (block) share of the region's genes raised more than 2-fold, measured on held-out genes: cells
                                 are picked with one half of the region's genes and the other half is tested (region_scores)
      region_genes               (block) genes of adata in the region (filter rare genes first); under min_region_genes the
                                 per-cell call is unreliable
      program_cells_in_region    (block) share of the program's high-usage cells that are also region-high cells: do the
                                 cells that use the program carry the raised region?
      own_sample_pct, own_sample_pct_control    (block) % of flagged cells, and of other cells of the sample, whose profile
                                 outside the region is closest to this sample's: guards against cells of another sample
      flags                      what failed; '' when nothing did
      verdict                    'pass': no flag. 'borderline': a single flag that misses its cut-off narrowly, or no flag but a
                                 region too short to call. 'fail': anything else
      robust                     verdict == 'pass': the program is reproducible inside its sample and not a known artefact. It
                                 does not say which cells use it: RNA of other cell types passes unless `gene_classes` names
                                 their markers. For a gene block this means: stable, big enough, the whole region raised
                                 on held-out genes, in this sample's own cells and (almost) nowhere else. It is a candidate
                                 genomic change, not a call.

    The cut-offs are arguments: min_cells, max_depth_r, min_region_fraction, min_region_genes, own_sample_margin, fold, min_r.
    Fix them before looking at the result."""
    grp = adata.obs[sample_key].astype(str).to_numpy()
    sub = adata[grp == str(sample)].copy()
    Z = programs.spectra_z
    U = programs.usage.reindex(sub.obs_names).dropna()
    k = Z.shape[0]
    X = sub[U.index].layers[layer] if layer else sub[U.index].X
    depth = np.log(np.maximum(np.asarray(sp.csr_matrix(X).sum(1)).ravel(), 1))
    seeds = pd.Series(0, index=Z.index)
    for i in range(n_seeds):
        Zi = _refit(sub, k, f"{_safe(sample)}_seed{i}", out_dir, seed + 1000 + i, n_restarts, device, genes, n_hvg, layer)
        C = corr_rows(Z, Zi)
        for p in Z.index:
            b = C.loc[p].idxmax()
            seeds[p] += int(C.loc[p, b] >= min_r and C[b].idxmax() == p)
    halves = pd.Series(0, index=Z.index)
    rng = np.random.default_rng(seed)
    for s in range(n_splits):
        m = rng.random(sub.n_obs) < 0.5
        Zh = [_refit(sub[mm].copy(), k, f"{_safe(sample)}_split{s}_{h}", out_dir, seed + 2000 + s, n_restarts, device, genes, n_hvg, layer)
              for h, mm in (("a", m), ("b", ~m))]
        Ca, Cb = corr_rows(Z, Zh[0]), corr_rows(Z, Zh[1])
        for p in Z.index:                                       # some program of each half matches it (r >= min_r); a half
            halves[p] += int(Ca.loc[p].max() >= min_r and Cb.loc[p].max() >= min_r)   # may merge or split it at this k
    gb = gene_blocks(programs, gene_pos, n_top=n_top) if gene_pos is not None else None
    rows = []
    for p in (Z.index if only is None else [q for q in Z.index if str(q) in {str(o) for o in only}]):
        top = Z.loc[p].sort_values(ascending=False).index[:n_top]
        cls = ""
        for name, pat in {**ARTEFACT, **(gene_classes or {})}.items():
            if name in ARTEFACT:                                # built-in classes: >= 20 % of the top genes (sex genes: >= 2)
                n = sum(bool(re.search(pat, g)) for g in top)
                hit = n >= (2 if name == "sex genes" else 0.2 * len(top))
            else:                                               # marker classes: >= 3 of the top 20 genes
                hit = sum(bool(re.search(pat, g)) for g in top[:20]) >= 3
            if hit:
                cls = name
                break
        r = {"program": p, "top_genes": ", ".join(top[:10]), "cells_high": int((U[p] >= high_usage).sum()), "mean_usage": round(float(U[p].mean()), 4),
             "r_log_counts": round(float(np.nan_to_num(np.corrcoef(U[p].values, depth)[0, 1])), 2), "seeds_found": f"{int(seeds[p])}/{n_seeds}",
             "halves_found": f"{int(halves[p])}/{n_splits}", "gene_class": cls, "block": False}
        flags, narrow, short = [], [], False

        def flag(text, is_narrow=False):
            flags.append(text)
            narrow.append(bool(is_narrow))

        if r["cells_high"] < min_cells:
            flag("few cells", r["cells_high"] >= 0.8 * min_cells)
        need = int(np.ceil(2 * n_seeds / 3))
        if n_seeds and seeds[p] < need:
            flag("not stable across random starts", seeds[p] == need - 1 and need > 1)
        need_h = int(np.ceil(n_splits / 2))
        if n_splits and halves[p] < need_h:
            flag("not found in halves", halves[p] == need_h - 1 and need_h > 1)
        if abs(r["r_log_counts"]) >= max_depth_r:
            flag("follows depth", abs(r["r_log_counts"]) < max_depth_r + 0.05)
        if cls:
            flag(cls)
        if gb is not None and bool(gb.loc[p, "block"]):
            r.update({"block": True, "chromosome": gb.loc[p, "chromosome"], "from_Mb": gb.loc[p, "from_Mb"], "to_Mb": gb.loc[p, "to_Mb"],
                      "n_block": int(gb.loc[p, "n_block"])})
            rg = region_genes(adata, gene_pos, r["chromosome"], r["from_Mb"], r["to_Mb"])
            try:
                ratio, tab = region_scores(adata, rg, groupby=sample_key, fold=fold, min_region_counts=min_region_counts, layer=layer)
            except ValueError:
                flag("region too sparse to check")
            else:
                own = tab.loc[str(sample)]
                partners = {str(x) for x in (shared_with or {}).get(p, (shared_with or {}).get(str(p), []))}
                others = tab.drop(index=[i for i in tab.index if i == str(sample) or i in partners])
                raised = own.heldout_raised
                short = own.region_genes < min_region_genes
                r.update({"region_genes": int(own.region_genes), "region_cells_own": int(own.high_cells), "region_pct_own": float(own.pct_high),
                          "region_pct_others_max": float(others.pct_high.max()) if len(others) else np.nan,
                          "region_genes_raised": float(raised) if raised == raised else np.nan,
                          "region_genes_raised_same_cells": round(float(own.genes_2x_in_high / own.region_genes), 2) if own.high_cells >= 20 else np.nan})
                if own.high_cells < min_cells:
                    flag("region raised in few cells", own.high_cells >= 0.8 * min_cells)
                if raised != raised and own.high_cells >= min_cells:
                    flag("region could not be tested on held-out genes")
                if raised == raised and raised < min_region_fraction:
                    flag("region not raised as a whole", raised >= min_region_fraction - 0.1)
                if len(others) and others.pct_high.max() >= max(1.0, own.pct_high / 2):
                    flag("region also raised in another sample")
                Xr = adata[:, rg].layers[layer] if layer else adata[:, rg].X
                hi = pd.Series((ratio.values > fold) & (np.asarray(sp.csr_matrix(Xr).sum(1)).ravel() >= min_region_counts), index=adata.obs_names)
                prog_cells = U.index[U[p] >= high_usage]
                if len(prog_cells):
                    r["program_cells_in_region"] = round(float(hi.reindex(prog_cells).fillna(False).mean()), 2)
                if own.high_cells >= 20:
                    a_, b_ = _own_sample(adata, sample_key, str(sample), hi.values, rg, layer=layer)
                    r.update({"own_sample_pct": a_, "own_sample_pct_control": b_})
                    if a_ == a_ and b_ == b_ and a_ < b_ - own_sample_margin:
                        flag("flagged cells do not look like this sample", a_ >= b_ - own_sample_margin - 10)
                if short:
                    r["note"] = f"short region ({int(own.region_genes)} genes): per-cell call unreliable"
        r["flags"] = "; ".join(flags)
        r["verdict"] = "pass" if (not flags and not short) else ("borderline" if ((not flags and short) or (len(flags) == 1 and narrow[0])) else "fail")
        r["robust"] = r["verdict"] == "pass"
        rows.append(r)
    return pd.DataFrame(rows).set_index("program")
