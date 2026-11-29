# cnmfgpu documentation

`cnmfgpu` runs consensus NMF (cNMF, Kotliar et al. 2019) with a batched PyTorch engine on the GPU, or with cNMF's original
scikit-learn engine. Install and quick start are in the [README](../README.md).

| Page | What it shows |
|---|---|
| [Examples](examples.md) | The three example notebooks: known programs recovered from simulated counts; states inside cell types of a public pancreas dataset; a public Xenium 5K mouse brain section |
| [Case studies](case-studies.md) | Where it was tested, by question: baseline programs of healthy tissue; baseline programs of disease and what changes after treatment. For each study: how much of its biology NMF confirms, and what clustering misses |
| [Benchmarks](benchmarks.md) | Speed against original cNMF, agreement between engines, and standard clustering vs cnmfgpu vs what the published studies report |
| [Shared and private programs](shared-and-private.md) | After the fit, across samples: programs that return in several samples, programs private to one, and private programs that look like a genomic change; with the checks for each |
| [States inside a cluster](states-within-clusters.md) | Proposed downstream use: fit cNMF inside each annotated cell type to find candidate states, with the checks that this needs |

## Install

```bash
pip install git+https://github.com/osamashiraz/cnmfgpu.git
```

## How the pieces fit

```
raw counts (after your cell QC)
   │  prepare      cNMF: over-dispersed genes (or your gene list), variance scaling
   │  factorize    30+ NMF restarts per k   ← GPU engine (default) or scikit-learn
   │  combine      cNMF
   │  k_selection  cNMF: stability and error per k
   ▼  consensus    cNMF: cluster restarts, drop outliers, refit usage, gene scores
Programs: usage (cells x programs), spectra_z / spectra_tpm (programs x genes)
   ├─ project        score new cells with the same programs
   ├─ replicate      half-vs-half across donors / animals
   └─ state_checks   for programs fitted inside one cell type
```

## Reviews

The package and benchmarks were reviewed on 2026-11-26 by four independent reviewer agents (single-cell, spatial transcriptomics,
cancer biology, developmental biology). Their corrections are applied in these pages and in the benchmark notebooks: counts of
"recovered" labels are described as an upper bound, split-half replication is reported next to every list of programs, donor- and
tumour-carried programs are named as such, and claims that rest on data outside this repository are marked.

Figures on these pages are drawn by `python docs/make_figures.py` from the tables in `benchmarks/results/` and `examples/`.
