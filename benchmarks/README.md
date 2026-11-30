# cnmfgpu benchmarks on public data

Results, figures and their interpretation are in [`docs/benchmarks.md`](../docs/benchmarks.md). This file says how the benchmarks
are built and how to rerun them.

## Protocol

One protocol for every dataset: genes in >= 3 cells; cNMF's 2,000 over-dispersed genes; 30 restarts per k on the GPU; k = the
largest k with stability >= 0.8, else the most stable k; programs read by their top-50 genes. The k grid differs by dataset
(`run_compare.py`), and the Leiden resolution is 1.0 except 0.8 for Dilly. No batch or donor correction is applied.

| Script | What it does | Output |
|---|---|---|
| `run_benchmark.py <dataset>` | PBMC 3k, paul15, Visium lymph node: k scan, programs, gene-set terms, labels, GPU vs original cNMF, random-half replication, Moran's I | `results/<dataset>/` |
| `summarize.py` | one table across those three | `results/summary.csv`, `results/engine_agreement.csv` |
| `run_speed.py [workers]` | factorisation time of one k: GPU, PyTorch on the CPU, cNMF with 1 and N processes | `results/speed.csv` |
| `run_compare.py <dataset>` | standard pipeline (normalise, 2,000 HVG, PCA, kNN, Leiden, UMAP, Wilcoxon markers) vs cnmfgpu vs reference labels, six datasets | `results/<dataset>/compare/` |
| `run_dilly_malignant.py` | malignant nuclei of the Dilly KPC tumours: pooled programs, per-sample programs and metaprograms, treatment tests | `results/dilly/malignant/` |
| `dilly_chr5_region.py` | per-nucleus expression of the chr5 *Cdk6 / Abcb1* region in the malignant nuclei, without NMF | `results/dilly/malignant/chr5_region_per_tumour.csv` |
| `dilly_vs_paper.py table_s8.csv` | recurring programs against the paper's metaprogram gene lists (Table S8, not redistributed) | `results/dilly/malignant/metaprograms_vs_paper.csv` |
| `dilly_cnv_check.py blocks` / `infercnv` | programs made of neighbouring genes (`cg.gene_blocks`); inferCNV at the chr5 region for the flagged nuclei (needs `infercnvpy`) | `results/dilly/malignant/gene_blocks.csv`, `chr5_infercnv.csv` |
| `dilly_shared_private.py` | `cg.recurrence` and `cg.private_checks` on the per-tumour fits: shared, partial and private programs, the permutation null, and the checks on every program that is not shared | `results/dilly/malignant/shared_private_programs.csv`, `shared_groups.csv`, `recurrence_null.json`, `private_checks.csv` |
| `run_araujo.py <h5ad>` | tumour cells of the Araujo KRAS G12C lung tumours (GSE270541): programs, per-tumour usage, treatment tests, comparison with the paper's clusters | `results/araujo/` |
| `run_tenx.py <folder> <name>` | a 10x Genomics public dataset (Xenium or Visium): programs against 10x's graph-based clusters | `results/tenx/<name>/` |
| `run_speed_tissue.py [workers] [mouse_brain] [k]` | speed and agreement of the GPU engine against cNMF on the public Xenium 5K mouse brain section | `results/speed_mouse_brain.csv`, `results/agreement_mouse_brain_*.csv` |
| `shines_tables.py <colon cancer folder>` | tables behind the "where NMF shines" figure (`docs/img/shines.png`) | `results/shines/` |
| `build_compare_notebooks.py` | builds and executes `notebooks/00_overview.ipynb` – `06_dilly.ipynb` (text in `notebook_text.py`, `dilly_cells.py`, `overview_cells.py`) | `notebooks/` |

In `results/summary.csv`, `engines_speedup` is for the whole run (prepare, factorise, combine, k selection); the speed tables in the
docs are for the factorisation alone and come from `results/speed.csv`.

## Scores and what they do not show

- **Label separated by a program**: for each reference label the best of all programs is taken after the fact, and AUROC >= 0.9
  counts as separated (0.75–0.9 partial). Several labels can share one program, so the count is an upper bound on "labels with their
  own program".
- **Reference labels** are the authors' labels for Baron and Dilly. For PBMC 3k and paul15 they are published clusterings of the
  same cells. For the Visium lymph node and Byrnes no labels are deposited: Leiden clusters of the same data are named by scoring
  short marker lists, so Leiden agrees with them by construction and two of the lymph-node names are wrong.
- **Gene-set terms** (PanglaoDB, MSigDB Hallmark; hypergeometric, BH) describe a program's top genes; with hundreds of overlapping
  terms almost every program gets one, so the count of programs with a term is not a quality score.
- **Random-half replication** splits cells or spots, not donors or sections; halves of one section are not independent.
- **Dilly treatment tests** use the tumour sample as the unit (Student t on logit mean usage, BH within comparison, hit = q < 0.1);
  KPC_3421L and KPC_3421S are probably one mouse.

## Data

- PBMC 3k, paul15, Visium lymph node: downloaded by scanpy on first use.
- Baron (GSE84133), Byrnes (GSE101099), Dilly (GSE269313): `data/download_pancreas.sh` (GEO), then for Dilly
  `data/convert_dilly.R` (Seurat RDS to mtx; needs R with Seurat) and `data/build_dilly.py`.
- Araujo (GSE270541): `data/download_araujo.sh`, then export to h5ad (see `DATA.md`).
- The eleven 10x Genomics sections for `run_tenx.py`: `data/download_tenx.sh`.
- `data/genesets.json`: PanglaoDB and MSigDB Hallmark gene sets.
- Sources, licences and what to cite for every dataset: [`DATA.md`](../DATA.md).

Downloaded data and cNMF run folders (`data/`, `runs/`) are not in the repository. What studies report is summarised in
`LITERATURE.md`; statements that were not re-checked against the papers are marked there.

## Rerun

```bash
pip install -e ".[dev]"
python benchmarks/run_benchmark.py pbmc3k          # ~5 min per dataset
python benchmarks/summarize.py
python benchmarks/run_speed.py 8
bash benchmarks/data/download_pancreas.sh           # run from benchmarks/data
python benchmarks/run_compare.py baron_human
python benchmarks/run_dilly_malignant.py
python benchmarks/build_compare_notebooks.py
python docs/make_figures.py
```
