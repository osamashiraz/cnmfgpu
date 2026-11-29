"""Tests on simulated data with known programs: every engine recovers them, engines agree, projection reproduces usage."""
import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import cnmfgpu as cg

K = 5


@pytest.fixture(scope="module")
def data():
    return cg.simulate(n_cells=1200, n_genes=400, n_identity=3, n_activity=2, genes_per_program=30, seed=1)


@pytest.fixture(scope="module")
def runs(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    res = {}
    for dev in ("auto", "cpu", "sklearn"):
        c = cg.ConsensusNMF(str(out), f"sim_{dev}")
        c.run(data, ks=[K], n_restarts=12, device=dev, n_hvg=400)
        res[dev] = (c, c.consensus(K, density_threshold=0.5))
    return res


def test_engines_recover_true_programs(data, runs):
    truth = data.uns["true_spectra"]
    for dev, (c, p) in runs.items():
        m = cg.match(truth, p.spectra_tpm)
        assert m.mutual.all(), dev
        assert m.r.min() > 0.9, (dev, m)


def test_engines_agree(runs):
    ref = runs["sklearn"][1].spectra_z
    for dev in ("auto", "cpu"):
        m = cg.match(ref, runs[dev][1].spectra_z)
        assert m.mutual.all() and m.r.min() > 0.95, (dev, m)


def test_projection_reproduces_usage(data, runs):
    c, p = runs["auto"]
    u, fit = cg.project(c, p, data)
    common = p.usage.index
    r = [np.corrcoef(u.loc[common, j], p.usage.loc[common, j])[0, 1] for j in p.usage.columns]
    assert min(r) > 0.999
    assert np.isfinite(fit).mean() > 0.99


def test_k_selection_table(runs):
    c, _ = runs["auto"]
    t = c.k_selection()
    assert {"k", "stability", "prediction_error"} <= set(t.columns)


def test_zero_count_genes_do_not_break_usage(tmp_path):
    a = cg.simulate(n_cells=400, n_genes=200, n_identity=2, n_activity=1, genes_per_program=20, seed=3)
    import scipy.sparse as sp
    X = a.X.toarray(); X[:, :5] = 0; a.X = sp.csr_matrix(X)                  # five genes without counts
    c = cg.ConsensusNMF(str(tmp_path), "zero")
    c.run(a, ks=[3], n_restarts=6, device="cpu", n_hvg=200)
    p = c.consensus(3, density_threshold=0.5)
    assert not p.usage_raw.isna().any().any()
    assert c.meta["dropped_genes_without_counts"] >= 5


def test_numeric_density_threshold_is_used_as_given(runs):
    c, _ = runs["cpu"]
    assert c.consensus(K, density_threshold=2).density_threshold == 2.0     # an int must not fall through to the 'auto' rule


def test_state_checks_flags_other_cell_type_and_single_sample(tmp_path):
    """Two 'cell types'; type A is fitted alone. A program made of type B's genes (contamination) and a program used in one
    sample only must be flagged; a program used in every sample must not."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp
    rng = np.random.default_rng(0)
    n, g = 900, 300
    base = rng.gamma(0.6, 1.0, g) + 0.05
    prof = {"A": base.copy(), "B": base.copy(), "state": base.copy(), "sample": base.copy()}
    prof["A"][:30] *= 8; prof["B"][30:60] *= 8; prof["state"][60:90] *= 8; prof["sample"][90:120] *= 8
    prof = {k_: v / v.sum() for k_, v in prof.items()}
    sample = np.repeat(["s1", "s2", "s3"], n // 3)
    w_state = np.where(rng.random(n) < 0.4, 0.4, 0.0)                        # a state present in every sample
    w_samp = np.where(sample == "s3", 0.4, 0.0)                              # a program carried by one sample
    w_b = np.where(rng.random(n) < 0.15, 0.4, 0.0)                           # contamination with type B's genes
    rate_a = ((1 - w_state - w_samp * 0.5 - w_b * 0.5)[:, None] * prof["A"] + w_state[:, None] * prof["state"]
              + 0.5 * w_samp[:, None] * prof["sample"] + 0.5 * w_b[:, None] * prof["B"])
    XA = rng.poisson(rate_a * 3000)
    XB = rng.poisson(np.tile(prof["B"], (300, 1)) * 3000)
    a = ad.AnnData(X=sp.csr_matrix(np.vstack([XA, XB]).astype(np.float32)),
                   obs=pd.DataFrame({"cell_type": ["A"] * n + ["B"] * 300, "sample": list(sample) + ["s1"] * 300},
                                    index=[f"c{i}" for i in range(n + 300)]), var=pd.DataFrame(index=[f"g{j}" for j in range(g)]))
    c = cg.ConsensusNMF(str(tmp_path), "A")
    c.run(a[a.obs.cell_type == "A"].copy(), ks=[4], n_restarts=10, device="cpu", n_hvg=300)
    p = c.consensus(4, density_threshold=0.5)
    T = cg.state_checks(p, a, "cell_type", "A", sample_key="sample", out_dir=str(tmp_path / "samples"), device="cpu", n_hvg=300, n_restarts=10)
    top = {q: set(p.spectra_z.loc[q].sort_values(ascending=False).index[:20]) for q in T.index}
    which = lambda lo, hi: max(top, key=lambda q: len(top[q] & {f"g{j}" for j in range(lo, hi)}))
    assert "other cell type: B" in T.loc[which(30, 60), "flags"]
    assert "one sample" in T.loc[which(90, 120), "flags"]
    assert T.loc[which(60, 90), "flags"] == ""


def test_gene_blocks_and_region_scores():
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(2000)]
    pos = pd.DataFrame({"chromosome": np.repeat([str(c) for c in range(1, 11)], 200), "start": np.tile(np.arange(200) * 500_000, 10)}, index=genes)
    block = genes[400:420]                                         # 20 neighbours on chromosome 3, 10 Mb
    spread = list(rng.choice(genes, 50, replace=False))
    out = cg.gene_blocks({"amplicon": block + spread[:30], "state": spread}, pos, n_null=200)
    assert out.loc["amplicon", "block"] and out.loc["amplicon", "chromosome"] == "3" and out.loc["amplicon", "n_block"] >= 20
    assert not out.loc["state", "block"]
    X = rng.poisson(1.0, (600, 2000)).astype(float)
    sample = np.repeat(["a", "b", "c"], 200)
    X[:60, 400:420] *= 6                                           # a subclone of 60 cells in sample a carries the gain
    ad = anndata.AnnData(sp.csr_matrix(X), obs=pd.DataFrame({"sample": sample}, index=[f"c{i}" for i in range(600)]), var=pd.DataFrame(index=genes))
    reg = cg.region_genes(ad, pos, 3, 0, 9.9)
    assert reg == block
    ratio, tab = cg.region_scores(ad, reg, groupby="sample")
    assert 50 <= tab.loc["a", "high_cells"] <= 60 and tab.loc["b", "high_cells"] == 0 and tab.loc["a", "genes_2x_in_high"] == 20


def _three_samples(seed=3, clone=True):
    A = cg.simulate(n_cells=2400, n_genes=600, n_identity=3, n_activity=1, seed=seed)
    rng = np.random.default_rng(1)
    A.obs["sample"] = rng.choice(["a", "b", "c"], A.n_obs)
    X = A.X.toarray()
    if clone:                                          # 150 cells of sample a carry a 4-fold gain of 25 neighbouring genes
        cells = np.flatnonzero((A.obs["sample"] == "a").to_numpy())[:150]
        X[np.ix_(cells, np.arange(200, 225))] = rng.poisson(X[np.ix_(cells, np.arange(200, 225))] * 3 + 1)
    A.X = sp.csr_matrix(X.astype(np.float32))
    pos = pd.DataFrame({"chromosome": np.repeat([str(c) for c in range(1, 7)], 100), "start": np.tile(np.arange(100) * 300_000, 6)},
                       index=A.var_names)
    return A, pos


def test_shared_and_private_programs(tmp_path):
    """Three samples share the simulated programs; sample a also has a subclone with a raised block of neighbouring genes."""
    A, pos = _three_samples()
    genes = list(A.var_names)
    fits = cg.fit_per_sample(A, "sample", str(tmp_path / "per_sample"), ks=[5], n_restarts=8, device="cpu", genes=genes)
    assert set(fits) == {"a", "b", "c"}
    means = pd.Series(np.asarray(A.X.mean(0)).ravel(), index=genes)
    rec = cg.recurrence(fits, min_samples=3, gene_means=means, n_null=100)
    assert len(rec.groups) >= 3 and rec.null["null_shared_groups_max"] == 0 and rec.null["p_shared_groups"] < 0.02
    assert rec.null["within_fitted_genes"]
    priv = rec.programs[(rec.programs["sample"] == "a") & (rec.programs.status == "private")]
    assert len(priv) >= 1
    kw = dict(gene_pos=pos, n_seeds=2, n_splits=1, n_restarts=8, device="cpu", genes=genes, min_cells=40)   # 150-cell clone, small data
    chk = cg.private_checks(fits["a"], A, "sample", "a", str(tmp_path / "checks"), **kw)
    blk = chk[chk.block]
    assert len(blk) == 1 and blk.chromosome.iloc[0] == "3" and blk.region_pct_others_max.iloc[0] < 1
    assert blk.region_cells_own.iloc[0] >= 75 and blk.region_genes_raised.iloc[0] >= 0.8
    assert blk.program_cells_in_region.iloc[0] >= 0.8
    assert blk.verdict.iloc[0] == "pass" and bool(blk.robust.iloc[0])
    assert str(blk.index[0]) in set(priv.program.astype(str))
    n = len(list((tmp_path / "checks").iterdir()))              # refits are cached by cells and parameters
    cg.private_checks(fits["a"], A, "sample", "a", str(tmp_path / "checks"), **kw)
    assert len(list((tmp_path / "checks").iterdir())) == n


def test_no_clone_gives_no_genomic_program(tmp_path):
    """Without a planted gain, no program of sample a passes as a genomic block."""
    A, pos = _three_samples(clone=False)
    genes = list(A.var_names)
    fits = cg.fit_per_sample(A, "sample", str(tmp_path / "per_sample"), ks=[5], n_restarts=8, device="cpu", genes=genes)
    chk = cg.private_checks(fits["a"], A, "sample", "a", str(tmp_path / "checks"), gene_pos=pos, n_seeds=2, n_splits=1, n_restarts=8,
                            device="cpu", genes=genes)
    assert not (chk.block & chk.robust).any()


def test_region_scores_ignores_depth_without_a_gain():
    """No gain anywhere, but very uneven depth and a sparse region: few cells are high and the region is not raised as a whole."""
    rng = np.random.default_rng(0)
    n, g = 3000, 400
    depth = rng.lognormal(np.log(600), 1.0, n)
    prof = rng.gamma(0.4, 1.0, g)
    prof /= prof.sum()
    X = rng.poisson(np.outer(depth, prof)).astype(np.float32)
    ad = anndata.AnnData(sp.csr_matrix(X), obs=pd.DataFrame({"sample": rng.choice(["a", "b", "c"], n)}, index=[f"c{i}" for i in range(n)]),
                         var=pd.DataFrame(index=[f"g{j}" for j in range(g)]))
    _, tab = cg.region_scores(ad, [f"g{j}" for j in range(100, 130)], groupby="sample")
    assert (tab.pct_high < 2).all()
    assert not (tab.heldout_raised.fillna(0) >= 0.8).any()
