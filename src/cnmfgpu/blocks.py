"""
Programs made of neighbouring genes, and a per-cell check of a genomic region.

In tumours a program whose top genes sit next to each other on one chromosome often reflects a copy-number gain of that segment
(an amplicon) rather than a cell state. `gene_blocks` flags such programs; `region_scores` then asks, without NMF, which cells
express the whole region above the rest. Both use expression only: they point to candidate segments, they do not call copy number.
"""
from __future__ import annotations

import gzip
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp


def read_gene_positions(path: str) -> pd.DataFrame:
    """Gene positions from a GTF (.gtf or .gtf.gz; 'gene' lines) or from a table with columns gene, chromosome, start (tab- or
    comma-separated, with a header). Returns a DataFrame indexed by gene name with columns chromosome (str) and start (int)."""
    if re.search(r"\.gtf(\.gz)?$", path):
        rows = []
        with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) < 9 or f[2] != "gene":
                    continue
                m = re.search(r'gene_name "([^"]+)"', f[8])
                if m:
                    rows.append((m.group(1), f[0], int(f[3])))
        d = pd.DataFrame(rows, columns=["gene", "chromosome", "start"])
    else:
        d = pd.read_csv(path, sep=None, engine="python")
        d = d.rename(columns={c: c.lower() for c in d.columns})[["gene", "chromosome", "start"]]
    d["chromosome"] = d.chromosome.astype(str).str.replace("^chr", "", regex=True)
    return d.dropna().drop_duplicates("gene").set_index("gene").astype({"start": int})


def _densest(chrom: np.ndarray, start: np.ndarray, window: float):
    """Largest number of genes on one chromosome within `window` bp; returns (count, chromosome, first start, last start)."""
    best = (0, None, 0, 0)
    for c in np.unique(chrom):
        s = np.sort(start[chrom == c])
        j = np.searchsorted(s, s + window, side="right")          # genes in [s_i, s_i + window]
        n = j - np.arange(len(s))
        i = int(n.argmax())
        if n[i] > best[0]:
            best = (int(n[i]), c, int(s[i]), int(s[j[i] - 1]))
    return best


def gene_blocks(programs, gene_pos: pd.DataFrame, n_top: int = 50, window: float = 10e6, n_null: int = 1000, min_genes: int = 6,
                seed: int = 14) -> pd.DataFrame:
    """Flag programs whose top genes are neighbours on a chromosome.

    programs   a Programs object, a programs x genes score table (e.g. Programs.spectra_z), or a dict {name: ranked gene list}
    gene_pos   DataFrame indexed by gene with columns chromosome and start (see read_gene_positions)
    n_top      top genes per program that are looked at
    window     size of the genomic window in bp

    One row per program: n_mapped (top genes with a position), n_block (most top genes inside one window), chromosome, from_Mb,
    to_Mb, block_genes (in genomic order), null_p99 (99th percentile of n_block for random gene sets of the same size, drawn from
    the genes of the table that have a position), p (share of random sets with n_block at least as large) and block (True when
    n_block >= min_genes and above every random set). Gene families that are clustered and co-regulated (Hox, keratins, olfactory
    receptors, histones, the mitochondrial genome) are flagged too: read the genes, then check the region with region_scores."""
    pos = gene_pos.copy()
    pos["chromosome"] = pos.chromosome.astype(str)
    if hasattr(programs, "spectra_z"):
        programs = programs.spectra_z
    if isinstance(programs, pd.DataFrame):
        universe = [g for g in programs.columns if g in pos.index]
        tops = {p: programs.loc[p].sort_values(ascending=False).index[:n_top].tolist() for p in programs.index}
    else:
        tops = {p: list(g)[:n_top] for p, g in programs.items()}
        universe = list(pos.index)
    uc, us = pos.loc[universe, "chromosome"].values, pos.loc[universe, "start"].values
    rng = np.random.default_rng(seed)
    null = {}
    rows = []
    for p, genes in tops.items():
        g = [x for x in genes if x in pos.index]
        if len(g) < 2:
            rows.append({"program": p, "n_mapped": len(g), "n_block": 0, "block": False})
            continue
        d = pos.loc[g]
        n, c, lo, hi = _densest(d.chromosome.values, d.start.values, window)
        if len(g) not in null:
            null[len(g)] = np.array([_densest(uc[i], us[i], window)[0]
                                     for i in (rng.choice(len(universe), len(g), replace=False) for _ in range(n_null))])
        z = null[len(g)]
        inb = d[(d.chromosome == c) & (d.start >= lo) & (d.start <= hi)].sort_values("start")
        rows.append({"program": p, "n_mapped": len(g), "n_block": n, "chromosome": c, "from_Mb": round(lo / 1e6, 2), "to_Mb": round(hi / 1e6, 2),
                     "block_genes": ", ".join(inb.index), "null_p99": float(np.quantile(z, 0.99)), "p": float((1 + (z >= n).sum()) / (1 + n_null)),
                     "block": bool(n >= min_genes and n > z.max())})
    return pd.DataFrame(rows).set_index("program")


def region_genes(adata, gene_pos: pd.DataFrame, chromosome, from_Mb: float, to_Mb: float, min_mean: float = 0.0) -> list:
    """Genes of adata inside a region, in genomic order (all of them, not only a program's top genes). With min_mean > 0, only
    genes with at least that mean count per cell; by default every gene of adata in the region (filter rare genes first)."""
    pos = gene_pos.loc[[g for g in adata.var_names if g in gene_pos.index]]
    m = pos[(pos.chromosome.astype(str) == str(chromosome)) & (pos.start >= from_Mb * 1e6) & (pos.start <= to_Mb * 1e6)].sort_values("start")
    genes = list(m.index)
    if min_mean > 0:
        mean = np.asarray(adata[:, genes].X.mean(0)).ravel()
        genes = [g for g, v in zip(genes, mean) if v >= min_mean]
    return genes


def region_scores(adata, genes, groupby: str | None = None, fold: float = 3.0, min_region_counts: int = 10, layer=None):
    """Per-cell check of a genomic region, independent of NMF.

    adata   raw counts (the cells of interest, e.g. the malignant cells)
    genes   the genes of the region (see region_genes)
    Returns (ratio, table). ratio: for every cell, the share of its counts that come from the region, divided by the median share
    over all cells. A cell is 'high' when its ratio is above `fold` AND it has at least `min_region_counts` counts in the region:
    in shallow cells one or two counts make a large ratio, so without the second condition low-depth cells are picked.
    table (when groupby is given): per group, cells, high_cells, pct_high, median_ratio, and
    genes_2x_in_high — in how many of the region's genes the high cells of that group are more than 2-fold above the groups
    without high cells (a whole region raised, not one gene) — and heldout_raised, the same share measured on held-out genes:
    the region's genes are split into two interleaved halves, cells are picked with one half (ratio > fold) and the other half is
    tested in them, both ways round, and the two shares are averaged (a half whose median is 0 uses its mean as the reference).
    A gene counts as raised when its observed counts in the high cells are more than 2-fold its expected counts from the
    reference groups at the same total depth, log2((observed + 1) / (expected + 1)) > 1, so genes with no counts are not
    raised by the pseudocount alone. Picking cells and testing genes on the same counts is
    partly circular (cells picked for a high total show raised genes), which the held-out share avoids; a real gain of the
    segment raises both halves, one dominant gene does not. NaN when the region has fewer than 6 genes or a half picks fewer
    than 20 cells of the group. Expression only: confirm candidates with a copy-number method."""
    X = adata.layers[layer] if layer is not None else adata.X
    genes = [g for g in genes if g in adata.var_names]
    idx = adata.var_names.get_indexer(genes)
    X = sp.csr_matrix(X)
    R = X[:, idx].toarray()
    tot = np.asarray(X.sum(1)).ravel()
    share = R.sum(1) / np.maximum(tot, 1)
    med = np.median(share)
    if med <= 0:
        raise ValueError("the region has no counts in at least half of the cells; too few genes or too little depth for this check")
    ratio = pd.Series(share / med, index=adata.obs_names, name="region_ratio")
    if groupby is None:
        return ratio, None
    grp = adata.obs[groupby].astype(str).values
    high = (ratio.values > fold) & (R.sum(1) >= min_region_counts)
    frac = pd.Series(high).groupby(grp).mean()
    rest = np.isin(grp, list(frac.index[frac <= 0.01]))
    if rest.sum() == 0:
        rest = ~high
    ref = R[rest].sum(0) / tot[rest].sum()                   # expected counts per total count, from the reference groups

    def raised(cells, idx):
        obs = R[cells][:, idx].sum(0)
        exp = ref[idx] * tot[cells].sum()
        return np.log2((obs + 1) / (exp + 1)) > 1

    halves = [np.arange(0, len(genes), 2), np.arange(1, len(genes), 2)]
    pick = []
    for h in halves:                                           # cells picked with one half of the genes only
        s = R[:, h].sum(1) / np.maximum(tot, 1)
        m_ = np.median(s)
        if m_ <= 0:                                            # half of the cells have no counts in these genes: use the mean
            m_ = s.mean()
        ok = R[:, h].sum(1) >= max(1, min_region_counts // 2)
        pick.append((s / m_ > fold) & ok if m_ > 0 else np.zeros(len(s), bool))
    rows = []
    for s in sorted(set(grp)):
        m = grp == s
        k = m & high
        up = int(raised(k, np.arange(len(genes))).sum()) if k.sum() >= 20 else np.nan
        held = []
        if len(genes) >= 6:
            for a_, b_ in ((0, 1), (1, 0)):
                kk = m & pick[a_]
                if kk.sum() >= 20:
                    held.append(float(raised(kk, halves[b_]).mean()))
        rows.append({groupby: s, "cells": int(m.sum()), "high_cells": int(k.sum()), "pct_high": round(100 * k.sum() / m.sum(), 2),
                     "median_ratio": round(float(np.median(ratio.values[m])), 2), "genes_2x_in_high": up,
                     "heldout_raised": round(float(np.mean(held)), 2) if len(held) == 2 else np.nan, "region_genes": len(genes)})
    return ratio, pd.DataFrame(rows).set_index(groupby)
