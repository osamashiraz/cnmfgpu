# Examples

The notebooks are built and executed by `python examples/build_examples.py --execute` (Jupyter kernel `cnmfgpu`).

## 1. Simulated data with known programs — [`examples/01_simulated.ipynb`](../examples/01_simulated.ipynb)

Counts are simulated from 8 known programs: 5 identity programs (each cell has one) and 3 activity programs (30 % of cells use one,
at 10–50 %). The notebook shows:

- **Choosing k.** Stability stays high up to the true k = 8 and falls beyond it; reconstruction error keeps falling and cannot
  choose k alone.
- **Recovery.** At k = 8 every true program has a mutual best match (gene profiles r 0.94–0.99; per-cell usage r 0.89–0.99).
- **Engines.** The GPU engine, the same engine on the CPU and cNMF's scikit-learn engine give the same 8 programs
  (r >= 0.9998 between engines).

```python
import cnmfgpu as cg
adata = cg.simulate(n_cells=3000, n_genes=1500, n_identity=5, n_activity=3, genes_per_program=40, seed=0)
c = cg.ConsensusNMF("runs", "sim")
ks = c.run(adata, ks=[5, 6, 7, 8, 9, 10, 12], n_restarts=30, n_hvg=1500)
prog = c.consensus(8)
cg.match(adata.uns["true_spectra"], prog.spectra_tpm)      # mutual best matches with the truth
```

Simulated data is the easy case: programs are independent, there are no donors, no ambient RNA and no doublets. It shows that the
engine and the consensus work, not how programs behave in real tissue.

## 2. States inside annotated cell types — [`examples/02_states_within_cell_types.ipynb`](../examples/02_states_within_cell_types.ipynb)

Human pancreatic islets (Baron et al. 2016, GSE84133; 4 donors). cNMF is fitted inside each cell type with at least 500 cells, and
`cg.state_checks` tests each program for donor, other-cell-type genes, depth and rarity. Results and discussion:
[States inside a cluster](states-within-clusters.md).

Needs the public data: `cd benchmarks/data && bash download_pancreas.sh`.

## 3. Programs in a tissue section — [`examples/03_tissue_section.ipynb`](../examples/03_tissue_section.ipynb)

Two crops of mouse pancreas sections measured with Xenium 5K, `s1` and `s2` (one section per animal). Each crop is one rectangle
holding 30 % of the cells of its section, chosen as the rectangle with the most acinar cells per mm² and the most transcripts per
cell (`examples/data/README.txt`).

| | s1 | s2 |
|---|---|---|
| Cells | 148,818 | 94,529 |
| Genes | 4,711 | 4,711 |
| Crop | 6.0 x 9.2 mm | 4.4 x 5.2 mm |
| Median transcripts per cell | 527 | 529 |
| Cells with fewer than 50 transcripts (flagged, not fitted) | 3,236 | 1,092 |
| Acinar-rich cells | 80 % | 88 % |

- **Fit on s1.** All 4,711 panel genes, k = 6 to 16, 30 restarts each: 10 min of factorisation on an Apple M3 Pro GPU (13 min with
  preparation and combining). Stability is 0.83 to 0.90 at every k, so the rule (largest k with stability >= 0.8) gives k = 16, the
  largest k tried; larger k was not scanned.
- **Programs.** By their top genes: three acinar programs (71 % of mean usage together), ductal (*Sox9*, *Epcam*), endothelial
  (*Pecam1*, *Plvap*), two fibroblast, macrophage (*Csf1r*, *Mrc1*), smooth muscle (*Myh11*, *Des*), islet beta (*Ins1*, *Mafa*),
  mesothelial (*Upk3b*, *Wt1*), B cell (*Cd79a*, *Ms4a1*), S phase (*Pcna*, *Uhrf1*), mitosis (*Mki67*, *Top2a*), neuronal (*Vip*,
  *Uchl1*) and one of liver-type plasma-protein genes (*Fgg*, *Apoa1*; mean usage 0.1 %).
- **Projection.** `s2` scored with the programs of `s1` has similar mean usage per program (for example ductal 0.062 and 0.060).
  The median fit score is lower in `s2` (0.075) than in `s1` (0.141), as expected for cells that were not in the fit.
- **Found again.** `s2` fitted on its own at k = 16: 11 of the 16 programs of `s1` have a mutual best match with r >= 0.7
  (r 0.79 to 0.96). Not found again: one of the two fibroblast programs (both match the same `s2` program), smooth muscle
  (r = 0.68, just under the cut-off), S phase (`s2` has one cell-cycle program, not two), the neuronal program and the
  plasma-protein program.

- **Same programs as original cNMF.** cNMF on 8 processes at k = 16 gives the same 16 programs (r >= 0.999 for every program) and
  takes 15.0 min for the 30 restarts; the GPU engine takes 2.6 min ([benchmarks](benchmarks.md)).

![Usage of four programs on the s1 crop](img/tissue_s1.png)

Limits of this example: two sections are the minimum for the "found again" check, not a replication study; the three acinar
programs were not tested for depth or segmentation effects; and the cell-type names above are read from top genes, not from an
annotation.

Needs `examples/data/s1_crop.h5ad` and `examples/data/s2_crop.h5ad`.

## 4. A public tissue section — [`examples/04_public_xenium_mouse_brain.ipynb`](../examples/04_public_xenium_mouse_brain.ipynb)

The same steps on data anyone can download: the 10x Genomics dataset
[Xenium Prime 5K, fresh frozen mouse brain hemisphere](https://www.10xgenomics.com/datasets/xenium-prime-fresh-frozen-mouse-brain)
(63,173 cells, 5,006 genes, median 1,088 transcripts per cell; CC BY 4.0). Get it with `bash examples/data/download_mouse_brain.sh`
(about 55 MB).

- **Fit.** 63,013 cells (160 cells with fewer than 50 transcripts are flagged and left out), all 5,006 panel genes, k = 10 to 30 in
  steps of 5, 30 restarts each: 6 min of factorisation on an Apple M3 Pro GPU (8 min with preparation and combining).
- **k.** Stability is 0.81 to 0.87 at every k, so the rule gives k = 30, the largest k tried; larger k was not scanned.
- **Programs.** By their top genes: astrocytes (*Gja1*, *Slc1a3*), oligodendrocytes (*Mog*, *Mag*), several excitatory-neuron
  programs with different layers and regions (*Slc17a7*, *Fezf2*; *Lamp5*; hippocampal *Neurod6*, *Spink8*), inhibitory neurons
  (*Gad1*, *Gad2*, *Sst*; *Pvalb*), striatal neurons (*Ppp1r1b*, *Gpr88*), thalamic neurons (*Prkcd*, *Ntng1*), cholinergic neurons
  (*Chat*, *Slc18a3*), microglia (*Cx3cr1*, *Tmem119*), oligodendrocyte precursors (*Pdgfra*, *Cspg4*), endothelium, pericytes,
  smooth muscle, meningeal fibroblasts, ependyma (*Foxj1*), choroid plexus (*Folr1*, *Kl*), border macrophages (*Mrc1*, *Cd163*),
  T cells and cycling cells.
- **Same programs as original cNMF.** cNMF on 8 processes at k = 30 gives the same 30 programs (29 at r >= 0.99, lowest 0.986) and
  takes 21.0 min for the 30 restarts; the GPU engine takes 2.1 min ([benchmarks](benchmarks.md)).
- **Two programs to distrust.** The two smallest programs (33 and 12 cells with usage >= 0.25) are made of gut-epithelium genes
  (*Cdx1*, *Cdx2*, *Vil1*, *Apoa1*), which are not expected in brain. They were not investigated; treat them as an artefact (a few
  odd cells, or probe background) until checked.

![Usage of four programs on the mouse brain section](img/tissue_mouse_brain.png)

Usage of four programs: excitatory neurons of the deep cortical layers, inhibitory neurons, oligodendrocytes (white matter) and
astrocytes. This is one section of one animal, so no program here is replicated, and the cell-type names are read from top genes,
not from an annotation.
