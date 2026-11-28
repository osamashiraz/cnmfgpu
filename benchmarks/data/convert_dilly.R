# convert_dilly.R — Dilly et al. 2024 (GSE269313) processed Seurat objects -> counts (MatrixMarket) + metadata + embeddings per tumour.
# Usage (from benchmarks/data):  Rscript convert_dilly.R
suppressMessages({library(Seurat); library(Matrix)})
dir.create("dilly/converted", showWarnings = FALSE)
for (f in sort(list.files("dilly", pattern = "processed_snRNAseq.rds.gz$", full.names = TRUE))) {
  s <- sub("_processed_snRNAseq.rds.gz", "", basename(f))
  out <- file.path("dilly/converted", s)
  if (file.exists(paste0(out, "_meta.csv"))) next
  tmp <- tempfile(fileext = ".rds")                 # GEO's .gz wraps an already-compressed RDS: unwrap the outer layer first
  system(paste("gzip -dc", shQuote(f), ">", shQuote(tmp)))
  o <- readRDS(tmp); unlink(tmp)
  if (!inherits(o, "Seurat")) stop(paste(s, "is not a Seurat object:", class(o)[1]))
  a <- DefaultAssay(o)
  cnt <- tryCatch(GetAssayData(o, assay = "RNA", layer = "counts"), error = function(e) GetAssayData(o, assay = "RNA", slot = "counts"))
  writeMM(cnt, paste0(out, "_counts.mtx"))
  writeLines(rownames(cnt), paste0(out, "_genes.txt"))
  writeLines(colnames(cnt), paste0(out, "_barcodes.txt"))
  write.csv(o@meta.data, paste0(out, "_meta.csv"))
  for (r in names(o@reductions)) if (r %in% c("umap", "pca")) write.csv(Embeddings(o, r)[, 1:min(2, ncol(Embeddings(o, r)))], paste0(out, "_", r, ".csv"))
  cat(s, ncol(cnt), "cells", nrow(cnt), "genes; default assay", a, "; meta:", paste(colnames(o@meta.data), collapse = ","), "\n")
}
