"""cnmfgpu — consensus NMF (cNMF) with a GPU (default) or CPU factorisation engine.

    import cnmfgpu as cg
    c = cg.ConsensusNMF("out", "run1")
    c.run(adata, ks=[5, 7, 9], n_restarts=30, device="auto")   # 'auto' = GPU if available; 'cpu'; 'sklearn' = original cNMF
    programs = c.consensus(7)
    usage_new, fit = cg.project(c, programs, other_adata)
"""
from .blocks import gene_blocks, read_gene_positions, region_genes, region_scores
from .core import ConsensusNMF, Programs
from .recurrence import Recurrence, fit_per_sample, private_checks, recurrence
from .engine import fit_restarts, pick_device
from .tools import corr_rows, match, project, replicate, simulate, state_checks

__version__ = "0.2.1"
__all__ = ["ConsensusNMF", "Programs", "fit_restarts", "pick_device", "project", "match", "corr_rows", "replicate", "simulate", "state_checks",
           "gene_blocks", "region_genes", "region_scores", "read_gene_positions",
           "fit_per_sample", "recurrence", "private_checks", "Recurrence"]
