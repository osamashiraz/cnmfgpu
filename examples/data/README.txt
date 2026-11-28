Example data for 03_tissue_section.ipynb: two crops of mouse pancreas sections, Xenium 5K (one section per animal).

  s1_crop.h5ad   148,818 cells x 4,711 genes, crop 6.0 x 9.2 mm   (fitted in the example)
  s2_crop.h5ad    94,529 cells x 4,711 genes, crop 4.4 x 5.2 mm   (scored by projection, then fitted on its own)

X                    raw counts (unsigned 16-bit, sparse)
obsm["spatial"]      cell centroid in um, measured from the corner of the crop
obs.sample           s1 / s2
obs.total_counts     transcripts of the 4,711 genes in the cell
obs.n_genes          genes with at least one count
obs.acinar_fraction  share of the cell's counts from Rnase1, Amy2a5, Amy1, Spink1, Bhlha15, Ptf1a, Rbpjl
obs.low_counts       True when total_counts < 50 (a flag; no cell was removed)

How the crops were chosen. Each crop is one rectangle that holds 30 % of the segmented cells of its section (29.7 % in both).
All rectangles on a 200 um grid with side ratio up to 3 and 29.5 - 30.5 % of the cells were scored by
(acinar cells per mm2) x (mean transcripts per cell); the highest-scoring rectangle was taken. An acinar cell here is a cell with
acinar_fraction >= 0.10 and >= 50 transcripts. The crops are 80 % (s1) and 88 % (s2) acinar cells by this definition and avoid the
non-pancreatic tissue on the slides. Genes: the panel genes kept in our analysis (4,711 of 5,006; control features removed).
Cells are renamed and ordered by position.
