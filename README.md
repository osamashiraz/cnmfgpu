# cnmfgpu — cNMF on the GPU, with checks for shared and private programs

[![tests](https://github.com/osamashiraz/cnmfgpu/actions/workflows/tests.yml/badge.svg)](https://github.com/osamashiraz/cnmfgpu/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24639129.svg)](https://doi.org/10.5281/zenodo.24639129)

![cnmfgpu in one picture: counts, batched NMF restarts on the GPU, cNMF consensus, programs and usage; then shared, private and genomic checks across samples; 21 min with cNMF against 2.1 min](https://raw.githubusercontent.com/osamashiraz/cnmfgpu/main/docs/img/overview.png)

`cnmfgpu` runs **consensus non-negative matrix factorisation (cNMF; Kotliar et al., *eLife* 2019)** to find gene-expression
programs in single-cell or spatial data, with a choice of engine for the expensive step (the many NMF restarts):

| `device=`                  | Engine                                                           | When                              |
| -------------------------- | ---------------------------------------------------------------- | --------------------------------- |
| `"auto"` (default)         | batched PyTorch HALS on the GPU — CUDA, else Apple MPS, else CPU | almost always                     |
| `"cuda"`, `"mps"`, `"cpu"` | the same engine on that device                                   | to force a device                 |
| `"sklearn"`                | cNMF's original scikit-learn engine (CPU; `workers=` processes)  | to reproduce classic cNMF exactly |

Gene selection, variance normalisation, combining restarts, the consensus (clustering of restart spectra, outlier filter, usage
refit, Z-score gene spectra) and k selection are cNMF's own code, so the output files are ordinary cNMF outputs. Two defaults differ
from cNMF: the PyTorch engine's stopping rule (below), and `density_threshold="auto"` (cNMF's 0.5 unless the restarts show a clear
outlier tail; pass a number to use it as given).

`cnmfgpu` does two things. It runs cNMF's many restarts as one batch on the GPU, which makes it fast enough to fit every sample
of a study on a laptop. And it adds what cNMF does not have: a way to assess the programs afterwards, across samples — which are
shared, which are private to one sample, and which private ones look like a genomic change
([shared and private programs](#after-the-fit-shared-and-private-programs)).

## Why this package

I made this GPU version of cNMF to speed up my own analyses on macOS. cNMF is slow on spatial data. A tissue section can have 100,000s to millions of cells, and cNMF fits the same model many times (30 or more
restarts at each of several k), one restart after another. While I was testing parameters on a laptop, each scan over k took so long
that it was hard to try things: on a public 63,000-cell mouse brain section, the restarts of a single k take 21 min with cNMF on
8 processes.

`cnmfgpu` runs all restarts of a k together as one batch on the GPU. It works on the Apple-silicon GPU of a MacBook Pro (and on
the CPU; on an NVIDIA GPU it was checked once, on a Colab T4), and the same fit takes 2.1 min there. A scan over five values of k takes 6 min. Everything except the
factorisation is cNMF's own code, and the programs agree with those of original cNMF (see
[Speed and agreement](#speed-and-agreement)).

## The idea in plain words

- **Program**: a set of genes that go up and down together across cells. Each program has a score for every gene; the top genes
  say what it is (for example insulin genes for beta cells, or cell-cycle genes).
- **Usage**: how much of a cell's expression each program explains. A cell can use several programs at once (a cell type plus a
  state), which a cluster label cannot show. The usages of one cell sum to 1.
- **k**: the number of programs. You choose it; the package helps by fitting several k.
- **Restart**: NMF starts from random numbers and can end in slightly different answers, so every k is fitted many times
  (30 by default). This repetition is what makes cNMF slow and is the part this package speeds up.
- **Consensus**: programs that come back in most restarts are kept and averaged; one-off answers are dropped.
- **Stability**: how tightly the restarts agree at a given k (0 to 1). High stability means the programs do not depend on the
  random start. It does not mean they are biologically real: for that, check that they come back in other samples.
- **Shared and private**: with several samples, a program fitted in one sample is shared when it comes back in others, and
  private when it is found in one sample only. Private programs need their own checks, because they have no other sample to come
  back in.

Documentation: [`docs/`](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/index.md) — [examples](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/examples.md), [case studies](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/case-studies.md), [shared and private programs](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/shared-and-private.md), [benchmarks: speed and study vs NMF](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/benchmarks.md),
[states inside a cluster](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/states-within-clusters.md).

## Install

```bash
pip install git+https://github.com/osamashiraz/cnmfgpu.git
```

Python >= 3.10. This pulls `cnmf` 1.7.1, PyTorch, scanpy and anndata. A fresh environment is the safest:

```bash
conda create -n cnmfgpu python=3.12 pip -y
conda activate cnmfgpu
pip install git+https://github.com/osamashiraz/cnmfgpu.git
python -c "import cnmfgpu as cg; print(cg.pick_device())"     # cuda, mps or cpu
```

- **NVIDIA GPU**: if `pick_device()` prints `cpu`, install the PyTorch build for your CUDA version first
  (see https://pytorch.org/get-started/locally/), then install `cnmfgpu`.
- **Apple silicon**: the default PyTorch wheel uses the GPU through MPS; nothing else to do.
- **macOS**: take torch and scikit-learn from pip in one environment. Mixing conda's OpenMP with torch's wheel can crash on import
  ("OMP: Error #15"). If a CPU run hangs (PyTorch and scikit-learn each bring an OpenMP runtime), set `OMP_NUM_THREADS=1`
  before starting Python; the tests do this themselves (`tests/conftest.py`).

To work on the code or rerun the examples and benchmarks:

```bash
git clone https://github.com/osamashiraz/cnmfgpu.git
cd cnmfgpu
pip install -e ".[dev]"        # + pytest, matplotlib, notebooks
pytest -q tests                # 11 tests on simulated data, ~30 s
```

## Quick start

```python
import scanpy as sc
import cnmfgpu as cg

adata = sc.datasets.pbmc3k()                      # RAW counts (cells x genes)
c = cg.ConsensusNMF("cnmf_runs", "pbmc")
ks = c.run(adata, ks=[5, 6, 7, 8, 9, 10], n_restarts=30, device="auto")
print(ks)                                         # k, stability, prediction_error

prog = c.consensus(8)                             # Programs at k = 8
prog.usage                                        # cells x programs, rows sum to 1
prog.spectra_z                                    # programs x genes (use for top genes)
prog.top_genes(20)

new_usage, fit = cg.project(c, prog, other_adata) # score new cells with the same programs
```

Input must be raw counts after your own cell QC. Cells and genes without counts are dropped (the numbers are in `c.meta`), so
`prog.usage.index` can be a subset of `adata.obs_names`.

## What you get

- **`ConsensusNMF(output_dir, name)`** — `prepare(adata, ks, n_restarts=30, seed=14, genes=None, n_hvg=2000)`,
  `factorize(device="auto")`, `combine()`, `k_selection()`, `consensus(k, density_threshold="auto")`, or `run(...)` for the first
  four. `genes=` fixes the genes to factorise; otherwise cNMF picks `n_hvg` over-dispersed genes.
- **`Programs`** — `usage`, `usage_raw`, `spectra_z`, `spectra_tpm`, `top_genes(n)`, `names()` (`P3 GENE1 GENE2`, no interpretation).
- **`project(run, programs, adata)`** — usage of new cells with the programs held fixed (cNMF's own refit), plus `fit_r2` per cell:
  the share of the cell's scaled expression the programs explain. It is not a centred R² and it rises with sequencing depth, so
  compare cells of similar depth; low values flag cells unlike the training cells, including low-quality cells.
- **`state_checks(programs, adata, groupby, group, sample_key)`** — for programs fitted inside one cell type: is each program rare,
  carried by one sample, made of another cell type's genes, following depth, found again when samples are fitted alone?
  See [states inside a cluster](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/states-within-clusters.md).
- **`replicate(adata, groupby, k, reference, out_dir)`** — half-vs-half replication across groups (animals, donors): split the
  groups in two, fit each half, and count a program when the halves' matched programs are each other's best match (Z-spectra
  r >= 0.7) in >= 80 % of splits. Needs enough groups to give different splits (4 donors give only 3).
- **`fit_per_sample(adata, sample_key, out_dir)`**, **`recurrence(fits)`**, **`private_checks(programs, adata, sample_key, sample,
  out_dir, gene_pos)`** — programs shared across samples and private to one; see
  [shared and private programs](#after-the-fit-shared-and-private-programs).
- **`gene_blocks(programs, gene_pos)`**, **`region_genes(...)`**, **`region_scores(adata, genes, groupby)`**,
  **`read_gene_positions(path)`** — programs made of neighbouring genes, and a per-cell check of a genomic region.
- **`match(a, b)`, `corr_rows(a, b)`** — compare programs between runs; **`simulate(...)`** — counts from known programs;
  **`fit_restarts(X, k, seeds, device)`** — the engine alone.

## Choosing k and the density threshold

- **k**: cNMF's stability (silhouette of the restart spectra) and reconstruction error per k. Error always falls with k. A simple,
  pre-specifiable rule is the largest k with stability >= 0.8 (else the most stable k). The 0.8 is a convention, the rule can land
  on the edge of the k grid, and stability only says that restarts on the same cells agree. At a k near the cut-off the programs
  can change with the seed (PBMC 3k at k = 10: one program appears in 7 of 11 seeds), so refit the chosen k with a few seeds or
  more restarts.
- **density threshold**: `"auto"` looks for a gap in the histogram of restart-spectrum densities (outlier restarts), else uses
  cNMF's 0.5. `("fraction", 0.02)` removes the same share of restarts in every run.
- **Stopping rule**: the PyTorch engine stops a restart when its objective falls by less than `tol` (default 1e-6, relative) over
  10 iterations; scikit-learn stops on a projected-gradient criterion (cNMF default 1e-4). The two numbers are not the same quantity.

## How many genes

Every gene gets a score on every program (`spectra_z`, `spectra_tpm`); the genes passed to the factorisation only steer which
programs are found. `prepare(adata, ks, n_hvg=N)` uses cNMF's top-N over-dispersed genes (default 2,000); `genes=[...]` gives an
exact list. The guidance below comes from my sensitivity tests (public Baron pancreas and Dilly KPC nuclei, and Xenium 5K
tissue sections). The tables of those tests are not in this repository, so treat it as a starting point and check it on your data
by fitting at two or three gene numbers and comparing with `cg.match`.

- **Targeted panels (Xenium, CosMx)**: use the panel genes (`genes=...`) rather than a subset. First remove control features
  (negative-control probes and codewords, blank / unassigned codewords) and genes seen in very few cells, and flag cells with very
  few transcripts: with `genes=` nothing is filtered for you, and a gene seen in three cells gets the same weight as any other.
- **Whole transcriptome**: 2,000 genes recovers cell types; 4,000–6,000 can add state programs. More genes also bring more donor-
  or sample-specific programs, lower stability and more memory.
- Choose k at the gene number of the final fit.

## Speed and agreement

![Time to factorise one k with 30 restarts, four engines, five datasets](https://raw.githubusercontent.com/osamashiraz/cnmfgpu/main/docs/img/speed.png)

**Where the speed comes from.** cNMF fits the same model many times from different random starts (30 restarts per k), and its
scikit-learn engine runs them one after another, each one reading the whole data matrix again. cnmfgpu stacks the 30 restarts of
a k into one batch and updates them together, with a HALS update made almost entirely of matrix products, in 32-bit numbers. The
comparison is therefore between a **batched engine** and cNMF's **one-restart-at-a-time engine**, more than between GPU and CPU:

- batching alone, on the CPU, is already 23–41x faster than one-process cNMF on the small datasets below;
- the GPU adds a factor of 1–2 on small data and more as cells x genes grows (10x over 8-process cNMF on 63,000 cells);
- without a GPU, `device="cpu"` keeps most of the gain;
- the stopping rule differs from cNMF's, so the number of iterations is not identical; the programs were checked to match
  (next section).

**Genes factorised in the benchmarks.** Targeted panels use **all panel genes** (`genes=`): the Xenium Prime 5K sections (5,001 and
5,006 genes) and the smaller Xenium panels (377–474 genes). Whole-transcriptome data (scRNA-seq, snRNA-seq, Visium, Visium HD) use
cNMF's default of **2,000 over-dispersed genes** (`n_hvg=2000`). Time grows with cells x genes, so the 5K timings are for the
full panel.

Factorisation of one k with 30 restarts, same prepared input for every engine (Apple M3 Pro, 12 cores; `benchmarks/run_speed.py`):

| Data (cells x genes factorised, k)                  | cNMF, 1 process | cNMF, 8 processes | cnmfgpu on the CPU | cnmfgpu on the GPU | GPU vs 1 process | GPU vs 8 processes |
| --------------------------------------------------- | --------------- | ----------------- | ------------------ | ------------------ | ---------------- | ------------------ |
| PBMC 3k (2,638 x 2,000, k = 10)                     | 45 s            | 14 s              | 1.8 s              | 1.8 s              | 25x              | 8x                 |
| paul15 (2,730 x 2,000, k = 12)                      | 87 s            | 23 s              | 3.8 s              | 2.0 s              | 43x              | 11x                |
| Visium lymph node (4,035 x 2,000, k = 16)           | 514 s           | 106 s             | 12 s               | 6.6 s              | 78x              | 16x                |
| Xenium mouse brain, public (63,013 x 5,006, k = 30) | not timed       | 21.0 min          | not timed          | 2.1 min            |                  | 10x                |

The GPU engine is 25–78x faster than original cNMF on one process and 8–16x faster than cNMF spread over 8 processes. Most of the gain is the batching, not the GPU: the same engine on the CPU is already 23–41x faster than one-process cNMF, and on data this small the GPU adds a factor of 1–2 (it matters more as cells x genes grows). Timings are single runs, rounded to 0.06 s. Gene selection, combining and the consensus are the same cNMF code for every engine and are not
in these times. On the public mouse brain section (`benchmarks/run_speed_tissue.py`) the gain over cNMF on 8 processes is 10x
(k = 30). A whole scan over five k (10 to 30) took 6 min of factorisation; preparation and combining add 2 to 3 min.

### On an NVIDIA GPU

One check on Google Colab (Tesla T4, PyTorch 2.14 with CUDA; `benchmarks/colab_cuda_test.ipynb` →
`benchmarks/results/colab_cuda_results.csv`), PBMC 3k, 2,000 genes, k = 10, 30 restarts:

| cNMF, 2 processes | cnmfgpu on the CPU | cnmfgpu on the T4 |
| ----------------- | ------------------ | ----------------- |
| 90 s              | 11 s               | 1.9 s             |

That is 47x against cNMF on Colab's 2 CPU cores, and the GPU programs match cNMF in 10 of 10 (all at r >= 0.99). The Colab CPU is
much slower than the laptop's, so do not compare these seconds with the table above. Tissue-sized data was not run on CUDA.

### Do the two engines give the same programs?

Yes, within the variation that different random starts give. The GPU engine solves the same problem as cNMF (Frobenius NMF, random
initialisation, coordinate descent) but is not bit-identical to scikit-learn, so each program of one engine is matched to its best
partner in the other and the gene scores are correlated (r = 1 means identical).

![r of gene scores between the GPU engine and original cNMF, one point per program](https://raw.githubusercontent.com/osamashiraz/cnmfgpu/main/docs/img/engine_agreement.png)

- **Simulation and paul15**: every program matches at r >= 0.9999 (12 of 12 on paul15).
- **Visium lymph node**: 16 of 16 match at r >= 0.95.
- **Xenium mouse brain, public** (k = 30): the GPU fit of the example matches cNMF in 30 of 30 programs (29 at r >= 0.99, the
  lowest 0.986). A second GPU fit with other random starts matches in 29 of 30 (26 at r >= 0.99).
- **PBMC 3k** (k = 10): 8 of 10 programs agree at r >= 0.99, one at r = 0.84 and one differs. Again this is variation between
  random starts at an unstable k, present in both engines: over 11 seeds each, the engines are not distinguishable (ARI vs labels
  0.706 vs 0.710; the FCGR3A-monocyte program found in 7 of 11 vs 9 of 11 runs).

What to take from this: where k is stable, both engines return the same programs. Where it is not, any two runs can differ by a
program, with either engine, so refit with another `seed` before relying on a program.

Memory: the cells x genes matrix is held densely in float32 (about 4 GB per million cells x 1,000 genes), and the engine also
holds restarts x cells x k values for the usage (30 restarts, 1 million cells, k = 20: 2.4 GB).

## Where NMF shines

Across the 20 public datasets, programs showed things a single cluster label per cell does not:

![What clustering shows, and what NMF programs add: three examples from the benchmark data](https://raw.githubusercontent.com/osamashiraz/cnmfgpu/main/docs/img/shines.png)

1. **Gradients, not bins.** In paul15, erythroid cells use three overlapping programs (*Gata2 / Apoe*, then *Car1*, then
   *Hba-a2*) that Leiden cuts into six clusters (figure, column 1). Baron ductal cells run along a continuum between a *CFTR* and a *KRT19*
   program, as the paper describes.
2. **One program across many clusters.** In colon cancer, a stem-like program (*LGR5*, *ASCL2*) is used by 73,622 cells and
   reaches a mean usage of 0.10 in 9 of 23 10x clusters, so no cluster represents it (column 2). Cycling and interferon programs behave
   the same way across cell types.
3. **Small populations without a cluster.** In the same section, enteroendocrine cells (1,648), enteric neurons (1,109),
   neutrophils (3,985) and glia (3,768) each have a program, while their cells are spread over 5 to 10 clusters (column 2, orange: enteroendocrine). In the
   healthy pancreas, mast cells (174) and nerve (160) do too.
4. **Technical and donor effects as their own axis.** In Baron, donor differences come out as separate programs instead of
   being mixed into the cell types. In the Araujo lung tumours, three of the paper's eight tumour-cell clusters have few counts
   per cell and are mostly a depth program or mixtures of other programs.
5. **Tumour states that pooled clustering hides.** On pooled malignant nuclei, 15 of 20 programs take at least 30 % of their
   usage from one tumour (column 3). Fitted inside each tumour and grouped with `recurrence`, the programs give 11 shared groups,
   including all six of the paper's metaprograms.
6. **Private genomic programs.** A program of neighbouring genes, checked cell by cell, recovers the chr5 *Cdk6 / Abcb1*
   amplification the paper found by exome sequencing: in 94 % of one tumour's malignant nuclei and in a 14 % subclone of another
   (the paper: 13 %).
7. **Treatment response per tumour.** In the Araujo tumours a mucinous program (*Tff1*, *Tff2*, *Agr2*) rises from 0.6–1.7 % of
   usage in vehicle tumours to 33–70 % at rechallenge, and an interferon / MHC class I program from 3–4 % to 14–55 % under
   active-state RAS inhibitors: one number per tumour, testable across replicates.
8. **Speed that makes it practical.** 560,594 cells over eight values of k in 16 minutes on a laptop GPU, and seven refits per
   sample for `private_checks`.

How much of the published biology NMF also confirms, study by study: [case studies](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/case-studies.md).

## Proposed use: states inside a cluster

After clustering and annotation, fit cNMF **inside one cell type** to look for states (stress, cycling, maturation, activation).
The scan is cheap — 5 to 10 seconds for seven values of k on 600–2,500 cells — but inside a homogeneous cell type most of the
variation is often donor, RNA from other cell types, or depth. So the proposal is a two-step routine: fit, then run
`cg.state_checks` and keep only programs that pass as *candidate* states.

```python
sub = adata[adata.obs.cell_type == "beta"].copy()
c = cg.ConsensusNMF("runs", "beta")
ks = c.run(sub, ks=[2, 3, 4, 5, 6, 7, 8])
prog = c.consensus(5)
checks = cg.state_checks(prog, adata, "cell_type", "beta", sample_key="donor", out_dir="runs/beta_donors")
```

Worked example with results, requirements and limits: [docs/states-within-clusters.md](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/states-within-clusters.md).

**In tumours.** The same routine on the malignant nuclei of 17 KPC pancreatic tumours (Dilly et al. 2024, GSE269313), with NMF run
inside each tumour and programs kept when they recur in at least 3 tumours, gives back all six metaprograms of the paper (23 to
31 of 50 genes shared with its gene lists). It also finds a run of neighbouring chr5 genes around *Cdk6*, *Abcb1a* and *Abcb1b*
in three MRTX1133-resistant samples and no other sample; the paper reports amplification of that region in two of them, and the
third fails the checks below. Of the 11 recurring groups, about half are not tumour-cell states (immune and collagen RNA,
ribosomal genes), and the resistance pattern is a description, not a test. Details are on the same page.

![Programs that recur across KPC tumours](https://raw.githubusercontent.com/osamashiraz/cnmfgpu/main/docs/img/dilly_tumour_programs.png)

## After the fit: shared and private programs

**Why.** In disease, some programs are shared by many patients or animals: cell cycle, hypoxia, a lineage state. Others are
private to one tumour or one tissue: a clone that carries its own genomic change, or an artefact of that sample. For tumour cells, a fit
on all samples pooled mixes the two, and mostly returns tumour identity. The two kinds also need different evidence. A shared program
is supported by coming back in other samples. A private one has no other sample to come back in, so it has to be shown to be
stable inside its sample and absent from the others.

**How.** Three steps, new in cnmfgpu and run after the programs are found:

```python
fits = cg.fit_per_sample(tumour, "sample", "runs/per_sample", ks=[4, 5, 6, 7, 8, 9])     # NMF inside each sample

rec = cg.recurrence(fits, min_samples=3, gene_means=means)        # which programs return in >= 3 samples
rec.groups            # the shared programs
rec.null              # the same rule after shuffling gene names inside each sample
rec.programs          # every program: shared, partial or private

pos = cg.read_gene_positions("genes.gtf.gz")      # your reference GTF, or a gene / chromosome / start table
cg.private_checks(fits["T1"], tumour, "sample", "T1", "runs/checks", gene_pos=pos)       # the programs of one sample
```

| Step                                                        | Question                               | What it checks                                                                                                                                                                                                                                                                |
| ----------------------------------------------------------- | -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `recurrence` | Is this program shared across samples? | It must return in at least 3 samples (or individuals, when several samples come from one), and the rule is re-run on shuffled gene names (matched for expression, within each sample's fitted genes) to show the overlap is not chance |
| `private_checks` | Is this private program reproducible? | It must return with other random starts and be found again in halves of the sample's cells, be used by enough cells, and not be depth, sex, mitochondrial, ribosomal or heat-shock genes, or marker genes of other cell types that you name |
| `gene_blocks` and `region_scores` (inside `private_checks`) | Is it a genomic change? | The top genes must be neighbours on a chromosome; then, without NMF, the whole region must be raised cell by cell (with enough counts per cell that shallow cells are not picked by chance), tested on held-out genes, in a subset of this sample's own cells and in no other sample. Verdict: pass, borderline or fail |

**In cancer.** A private program whose genes sit side by side on a chromosome can be the footprint of a copy-number gain in
that tumour, or in a subclone of it. In the KPC tumours of Dilly et al. 2024 the 132 per-tumour programs split into 50 shared,
20 partial and 62 private. The shared ones include the paper's six metaprograms (and, in about half of the groups, immune,
collagen and ribosomal programs). Of 11 gene blocks, two pass every check, and both are regions the paper found amplified by
exome sequencing: chr5 *Cdk6 / Abcb1a / Abcb1b* in 94 % of one tumour's malignant nuclei and in a subclone of 14 % of another's
(the paper: 13 %). The paper's *Yap1* amplification is not recovered: its region is short (14 genes) and fails the whole-region
test. Details: [shared and private programs](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/shared-and-private.md).

**What it does not do.** All of this reads expression. A program that passes is a candidate: confirm a genomic change with a
copy-number method or DNA. Fitting NMF per tumour and grouping the programs into shared "metaprograms" is established (Tirosh et
al. 2016, Puram et al. 2017, Neftel et al. 2019, Kinker et al. 2020, Barkley et al. 2022, Gavish et al. 2023), and tumour-specific
programs that follow copy number are long known. What cnmfgpu adds is to package that workflow with a permutation null for the
grouping and a per-program audit of what is left over.

## Spatial data

- **Usage is not a cell-type proportion.** Rows sum to 1 in variance-scaled expression space. For proportions in Visium spots use
  a deconvolution method (cell2location, RCTD).
- **Segmented cells (Xenium, CosMx)**: filter or flag low-transcript cells and control features before fitting; programs made of a
  neighbouring cell type's genes are usually segmentation bleed (`state_checks` flags them).
- **One section is n = 1.** Neighbouring spots or cells are not independent, so stability and split-half replication on one
  section are optimistic; replicate across sections and animals.

## Examples

- [`examples/01_simulated.ipynb`](https://github.com/osamashiraz/cnmfgpu/blob/main/examples/01_simulated.ipynb) — 8 known programs (5 identity, 3 activity): recovered, choosing k,
  three engines compared.
- [`examples/02_states_within_cell_types.ipynb`](https://github.com/osamashiraz/cnmfgpu/blob/main/examples/02_states_within_cell_types.ipynb) — cNMF inside the cell types of the
  Baron human pancreas data, with `state_checks`.
- [`examples/03_public_xenium_mouse_brain.ipynb`](https://github.com/osamashiraz/cnmfgpu/blob/main/examples/03_public_xenium_mouse_brain.ipynb) — a tissue section, on public data:
  10x Genomics Xenium Prime 5K mouse brain hemisphere (63,173 cells, 5,006 genes; `bash examples/data/download_mouse_brain.sh`).
  k = 30; the programs read as astrocytes, oligodendrocytes, excitatory and inhibitory neuron types, striatal, thalamic and
  cholinergic neurons, microglia, vascular and meningeal cells, ependyma and choroid plexus. One section, so nothing is replicated;
  the two smallest programs carry gut-epithelium genes and should be distrusted.
- Rebuild / rerun: `python examples/build_examples.py --execute` (kernel `cnmfgpu`).

![Usage of four programs on the public mouse brain section](https://raw.githubusercontent.com/osamashiraz/cnmfgpu/main/docs/img/tissue_mouse_brain.png)

The public mouse brain section: excitatory neurons of the deep cortical layers, inhibitory neurons, oligodendrocytes and astrocytes.

## Benchmarks on public data

cnmfgpu was tested on healthy tissue and on disease, before and after treatment:

| Theme          | Question                                                                                                      | Datasets                                                                                                                                                                           |
| -------------- | ------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Healthy tissue | What are the baseline programs: cell types, and activities shared in homeostasis and development?             | PBMC 3k; Baron human pancreas; 10x Xenium human pancreas; paul15 bone marrow; Byrnes developing pancreas; Visium lymph node; Xenium 5K mouse brain                                 |
| Disease        | What are the baseline programs of the tumour and its surroundings, and which programs change after treatment? | Dilly KPC pancreatic tumours with MRTX1133; Araujo KRAS G12C lung tumours with RAS inhibitors; 10x sections of human pancreatic, colon and lung cancer (Xenium, Visium, Visium HD) |

Where each dataset comes from, how to download it and what to cite: [DATA.md](https://github.com/osamashiraz/cnmfgpu/blob/main/DATA.md).

Each study, with how much of its biology NMF confirms and what clustering misses: [case studies](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/case-studies.md). Simulated data with
known programs is used for the tests and the first example.

Six of these public datasets were run through one fixed protocol, standard clustering vs cnmfgpu vs what the studies report:
[docs/benchmarks.md](https://github.com/osamashiraz/cnmfgpu/blob/main/docs/benchmarks.md) (notebooks in `benchmarks/notebooks/`). In short: the large annotated populations have a
matching program in every dataset; populations of tens of cells and states defined by a few genes are missed; and many of the
additional programs are not replicated (4 of 10, 6 of 12 and 5 of 16 programs are found again in random halves of PBMC 3k, paul15
and the lymph node) or are carried by one donor, sample or tumour.

![Annotated populations separated by a program, per dataset](https://raw.githubusercontent.com/osamashiraz/cnmfgpu/main/docs/img/labels.png)

![Programs found again in random halves of the data](https://raw.githubusercontent.com/osamashiraz/cnmfgpu/main/docs/img/split_halves.png)

A seventh, treated lung tumours (Araujo et al. 2024), was compared with the paper's own clusters: its four described tumour-cell
states each have a program, and the treatment effects hold with four tumours per arm.

![The paper's tumour-cell clusters against program usage, and usage per tumour by treatment arm](https://raw.githubusercontent.com/osamashiraz/cnmfgpu/main/docs/img/araujo.png)

Eleven 10x Genomics public sections of human pancreas and of pancreatic, colon and lung cancer were compared with 10x's own clusters.
On Xenium most clusters have a program, and the programs without a cluster are cycling cells, interferon response and small
populations; 560,594 cells were fitted across eight values of k in 16 min on a laptop.

![10x clusters separated by a program, programs with no cluster, and time](https://raw.githubusercontent.com/osamashiraz/cnmfgpu/main/docs/img/tenx.png)

## Related tools

How `cnmfgpu` differs from other public code, from their READMEs and documentation as read on 2026-11-28. None of them was run or
timed here, so this table compares what each offers, not how fast it is.

| Tool                                                                                                           | What it is                                                                                         | GPU                                                                  | Apple-silicon GPU          |
| -------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | -------------------------- |
| [cNMF](https://github.com/dylkot/cNMF) (Kotliar lab)                                                           | The reference implementation; `cnmfgpu` wraps version 1.7.1                                        | None documented; scikit-learn on CPU processes                       | No                         |
| [omicverse `single.cNMF`](https://omicverse.readthedocs.io/en/latest/api/reference/omicverse.single.cNMF.html) | cNMF inside the omicverse toolkit                                                                  | `use_gpu=True`; backend not documented, device given as a CUDA index | Not mentioned              |
| [nmf-torch](https://github.com/lilab-bcb/nmf-torch)                                                            | One NMF fit in PyTorch (HALS, MU, BPP)                                                             | CUDA                                                                 | No (falls back to the CPU) |
| [genepattern/nmf-gpu](https://github.com/genepattern/nmf-gpu)                                                  | NMF consensus clustering of samples (CuPy), not gene programs                                      | CUDA                                                                 | Not mentioned              |
| `cnmfgpu`                                                                                                      | cNMF with all restarts of a k fitted as one batch in PyTorch; cNMF's own code for every other step | Apple MPS; CUDA (checked on one Colab T4)                            | Yes                        |

What is specific to this package: it runs on the GPU of a Mac laptop, it fits the restarts together instead of one after another,
it writes ordinary cNMF output files, and it comes with a benchmark against original cNMF (speed, and whether the programs agree).
If you already use omicverse on an NVIDIA GPU, its cNMF may serve you as well; I have not compared the two.

## Limitations

- cNMF is not batch-aware: donor, sample and tumour differences become programs. Check every program against the sample.
- Programs are gene sets that co-vary; a program is not a cell type, a lineage or a state until it is replicated and validated.
- Shared and private programs, and gene blocks, are read from expression. A private gene block is a candidate copy-number change,
  not a call; short regions (under about 20 expressed genes) and co-expressed gene families cannot be told apart from a gain.
- The benchmarks were run on one machine (Apple M3 Pro). The NVIDIA (CUDA) path was checked once, on a Colab Tesla T4 with
  PBMC 3k; tissue-sized data has not been run on CUDA.

## How to cite

Shah O. S. (2026). *cnmfgpu: GPU-accelerated consensus NMF for single-cell and spatial transcriptomics* (version 0.2.2).
Zenodo. https://doi.org/10.5281/zenodo.24639129

This DOI always points to the latest version; version 0.1.0 itself is https://doi.org/10.5281/zenodo.24639130.

Please also cite cNMF (Kotliar et al. 2019, below): the method, and all code except the factorisation engine, are theirs.
Changes between versions are in [CHANGELOG.md](https://github.com/osamashiraz/cnmfgpu/blob/main/CHANGELOG.md). GitHub shows a "Cite this repository" button from [`CITATION.cff`](https://github.com/osamashiraz/cnmfgpu/blob/main/CITATION.cff).

## References

- Kotliar D. et al. Identifying gene expression programs of cell-type identity and cellular activity with single-cell RNA-Seq.
  *eLife* 8, e43803 (2019) — cNMF.
- Cichocki A. & Phan A.-H. Fast local algorithms for large scale nonnegative matrix and tensor factorizations. *IEICE Trans.
  Fundamentals* E92-A, 708–721 (2009) — HALS.
- Tirosh I. et al. Dissecting the multicellular ecosystem of metastatic melanoma by single-cell RNA-seq. *Science* 352, 189–196
  (2016) — per-tumour programs; copy number inferred from expression.
- Puram S. V. et al. Single-cell transcriptomic analysis of primary and metastatic tumor ecosystems in head and neck cancer.
  *Cell* 171, 1611–1624 (2017).
- Neftel C. et al. An integrative model of cellular states, plasticity, and genetics for glioblastoma. *Cell* 178, 835–849 (2019).
- Kinker G. S. et al. Pan-cancer single-cell RNA-seq identifies recurring programs of cellular heterogeneity. *Nat. Genet.* 52,
  1208–1218 (2020).
- Barkley D. et al. Cancer cell states recur across tumor types and form specific interactions with the tumor microenvironment.
  *Nat. Genet.* 54, 1192–1201 (2022).
- Gavish A. et al. Hallmarks of transcriptional intratumour heterogeneity across a thousand tumours. *Nature* 618, 598–606 (2023)
  — robust per-tumour programs and metaprograms.
- Dilly J. et al. Mechanisms of resistance to oncogenic KRAS inhibition in pancreatic cancer. *Cancer Discov.* 14, 2135–2161
  (2024) — benchmark data, GSE269313.
- Araujo H. A. et al. Mechanisms of response and tolerance to active RAS inhibition in KRAS-mutant non-small cell lung cancer.
  *Cancer Discov.* (2024), PMID 38975897 — benchmark data, GSE270541.

## Acknowledgement

Claude Code (Anthropic) was used in parts of the development and testing of this package, to help make it reproducible and
scalable.

## Licence

MIT, see [LICENSE](https://github.com/osamashiraz/cnmfgpu/blob/main/LICENSE). cNMF, which this package wraps, is also MIT-licensed.
