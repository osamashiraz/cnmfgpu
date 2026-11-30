# Changelog

## 0.2.2 — 2026-11-29

Data provenance, test reliability and wording; the method and results are unchanged.

- `DATA.md`: every dataset with its source, licence, download and citation (linked from the README and `benchmarks/README.md`).
- Download scripts for the eleven public 10x sections (`benchmarks/data/download_tenx.sh`) and the Araujo data
  (`download_araujo.sh`).
- `tests/conftest.py` sets `OMP_NUM_THREADS=1` so a plain pip install does not hang the CPU engine on macOS; CI now runs on
  macOS as well as Linux.
- `run_tenx.py` reads the filtered matrix when a 10x folder also holds a raw one.
- Wording: the "to our knowledge no existing tool" claim removed; the "robust" column renamed to "What it checks"; first
  person or neutral throughout.

## 0.2.1 — 2026-11-29

- New and redrawn figures: where NMF shines (`shines.png`), Dilly (`dilly.png`), labelled datasets (with Araujo) and engine
  agreement (with the CUDA run). Tables behind them: `benchmarks/shines_tables.py`.
- Version strings were left at 0.2.0 in the v0.2.1 tag; fixed on main.

## 0.2.0 — 2026-11-29

New: assessing programs across samples.
- `fit_per_sample`: NMF inside every sample.
- `recurrence`: which per-sample programs are shared (return in at least 3 samples), partial or private, with a permutation null.
- `private_checks`: robustness of one sample's private programs (other random starts, halves, depth, sex and quality genes) and,
  for programs made of neighbouring genes, a per-cell check of the region in that sample and in the others, tested on held-out
  genes. Verdicts: pass, borderline, fail; all cut-offs are arguments.
- `region_scores` also reports `heldout_raised`: the share of a region's genes raised, measured on genes not used to pick the cells;
  a cell needs `min_region_counts` counts in the region, and genes are compared with their expected counts at the same depth.
- `recurrence(individual=...)` counts sharing per patient or animal; its null shuffles only within each sample's fitted genes.
- `private_checks(gene_classes=...)` flags RNA of other cell types; refits are reused only for the same cells and parameters;
  `layer` is passed through.

Benchmarks and docs.
- Treated KRAS G12C lung tumours (Araujo et al. 2024) compared with the paper's clusters.
- Eleven 10x Genomics public sections (pancreas; pancreatic, colon and lung cancer; Xenium, Visium, Visium HD) compared with 10x's clusters.
- Case-studies page: datasets grouped as healthy tissue or disease, with what matched, what is new and what clustering misses.
- Examples and benchmarks use public data only; the example on two Xenium pancreas crops was removed.

## 0.1.0 — 2026-11-28

First release.

- Batched HALS NMF engine in PyTorch (CUDA, Apple MPS or CPU); all restarts of a k run as one batch.
- cNMF 1.7.1 does everything else (gene selection, consensus, k selection); `device="sklearn"` runs its original engine.
- `gene_blocks` and `region_scores`: flag programs made of neighbouring genes (candidate copy-number segments) and check the region per cell.
- Helpers to match programs between runs, project a fit onto new cells, and find states inside a cluster.
- Four example notebooks: simulated data, states within cell types, two Xenium pancreas crops, a public Xenium mouse brain section.
- Benchmarks of speed and of agreement with original cNMF on public single-cell data and on tissue sections.
