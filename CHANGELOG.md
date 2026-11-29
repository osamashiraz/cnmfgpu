# Changelog

## 0.1.0 — 2026-11-28

First release.

- Batched HALS NMF engine in PyTorch (CUDA, Apple MPS or CPU); all restarts of a k run as one batch.
- cNMF 1.7.1 does everything else (gene selection, consensus, k selection); `device="sklearn"` runs its original engine.
- `gene_blocks` and `region_scores`: flag programs made of neighbouring genes (candidate copy-number segments) and check the region per cell.
- Helpers to match programs between runs, project a fit onto new cells, and find states inside a cluster.
- Four example notebooks: simulated data, states within cell types, two Xenium pancreas crops, a public Xenium mouse brain section.
- Benchmarks of speed and of agreement with original cNMF on public single-cell data and on tissue sections.
