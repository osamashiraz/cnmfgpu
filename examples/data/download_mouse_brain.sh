#!/usr/bin/env bash
# Public example data for 03_public_xenium_mouse_brain.ipynb: 10x Genomics "Xenium Prime 5K, fresh frozen mouse brain hemisphere"
# (https://www.10xgenomics.com/datasets/xenium-prime-fresh-frozen-mouse-brain, CC BY 4.0). Downloads the count matrix and the
# cell table (about 55 MB) into examples/data/mouse_brain/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p mouse_brain
B="https://cf.10xgenomics.com/samples/xenium/3.0.0/Xenium_Prime_Mouse_Brain_Coronal_FF/Xenium_Prime_Mouse_Brain_Coronal_FF"
curl -L --fail -o mouse_brain/cell_feature_matrix.h5 "${B}_cell_feature_matrix.h5"
curl -L --fail -o mouse_brain/cells.parquet "${B}_cells.parquet"
ls -la mouse_brain
