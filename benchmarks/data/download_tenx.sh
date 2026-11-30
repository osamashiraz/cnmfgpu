#!/usr/bin/env bash
# The eleven 10x Genomics public sections used by run_tenx.py: the count matrix and 10x's analysis (graph-based clusters) of each.
# Run from benchmarks/data. Resumable: run again to continue. Visium HD binned outputs are large (several GB each); they are
# unpacked and the 8 µm bins are used. Then, for example:
#   python benchmarks/run_tenx.py benchmarks/data/tenx/xenium_pdac xenium_pdac
#   python benchmarks/run_tenx.py benchmarks/data/tenx/visiumhd_crc/binned_outputs/square_008um visiumhd_crc
set -euo pipefail
cd "$(dirname "$0")"
B=https://cf.10xgenomics.com/samples
dl() { mkdir -p "tenx/$1"; curl -sSfL -C - --retry 5 --retry-delay 10 -o "tenx/$1/${3##*/}" "$B/$2/$3"; echo "ok $1 ${3##*/}"; }
xen() { dl "$1" "xenium/$2" "$3_cell_feature_matrix.h5"; dl "$1" "xenium/$2" "$3_analysis.tar.gz"; }
vis() { dl "$1" "spatial-exp/$2" "$3_filtered_feature_bc_matrix.h5"; dl "$1" "spatial-exp/$2" "$3_analysis.tar.gz"; }
hd()  { dl "$1" "spatial-exp/$2" "$3_binned_outputs.tar.gz"
        [ -d "tenx/$1/binned_outputs/square_008um" ] || tar -xzf "tenx/$1/$3_binned_outputs.tar.gz" -C "tenx/$1"; }

xen xenium_pancreas_healthy 1.5.0/Xenium_V1_hPancreas_nondiseased_section  Xenium_V1_hPancreas_nondiseased_section
xen xenium_pancreas_ffpe    2.0.0/Xenium_V1_human_Pancreas_FFPE            Xenium_V1_human_Pancreas_FFPE
xen xenium_pdac             1.6.0/Xenium_V1_hPancreas_Cancer_Add_on_FFPE   Xenium_V1_hPancreas_Cancer_Add_on_FFPE
xen xenium_colon_cancer     1.6.0/Xenium_V1_hColon_Cancer_Add_on_FFPE      Xenium_V1_hColon_Cancer_Add_on_FFPE
xen xenium_lung_cancer      2.0.0/Xenium_V1_humanLung_Cancer_FFPE          Xenium_V1_humanLung_Cancer_FFPE
xen xenium5k_lung_cancer    3.0.0/Xenium_Prime_Human_Lung_Cancer_FFPE      Xenium_Prime_Human_Lung_Cancer_FFPE
vis visium_crc              1.2.0/Parent_Visium_Human_ColorectalCancer               Parent_Visium_Human_ColorectalCancer
vis visium11_crc            2.0.1/CytAssist_11mm_FFPE_Human_Colorectal_Cancer        CytAssist_11mm_FFPE_Human_Colorectal_Cancer
vis visium11_lung_cancer    2.0.1/CytAssist_11mm_FFPE_Human_Lung_Cancer              CytAssist_11mm_FFPE_Human_Lung_Cancer
hd  visiumhd_pancreas       3.0.0/Visium_HD_Human_Pancreas      Visium_HD_Human_Pancreas
hd  visiumhd_crc            3.0.0/Visium_HD_Human_Colon_Cancer  Visium_HD_Human_Colon_Cancer
echo DONE
