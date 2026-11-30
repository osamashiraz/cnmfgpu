#!/usr/bin/env bash
# Araujo et al. 2024 (GSE270541): the authors' integrated Seurat object of KRAS G12C lung tumours under RAS inhibitors (about
# 14 GB unpacked). Run from benchmarks/data. GEO's .rds.gz is compressed twice: it is unpacked once here, then readRDS() works.
# run_araujo.py needs this object exported to an h5ad of raw counts (RNA counts layer) and cell metadata (Treatment,
# DetailedID, TME, ...); see DATA.md at the top of the repository.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p araujo
F=GSE270541_2024_June_PersisterAtlasIntegrated.rds.gz
[ -s "araujo/$F" ] || curl -sSfL -C - --retry 5 --retry-delay 10 -o "araujo/$F" \
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE270nnn/GSE270541/suppl/$F"
[ -s "araujo/${F%.gz}" ] || gzip -dc "araujo/$F" > "araujo/${F%.gz}"
echo DONE
