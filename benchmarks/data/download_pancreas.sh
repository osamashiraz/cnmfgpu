#!/usr/bin/env bash
# Public pancreas datasets from GEO (per-sample supplementary files). Run from benchmarks/data.
set -e
g() { gsm=$1; f=$2; d=$3; pre=${gsm:0:$((${#gsm}-3))}nnn; [ -s "$d/$f" ] || { curl -sSf --retry 8 --retry-all-errors --retry-delay 5 -o "$d/$f.part" "https://ftp.ncbi.nlm.nih.gov/geo/samples/$pre/$gsm/suppl/$f" && mv "$d/$f.part" "$d/$f"; }; }
# Baron et al. 2016 (GSE84133): inDrop, human islets (4 donors) and mouse (2 strains); counts + assigned_cluster
for x in "GSM2230757 human1" "GSM2230758 human2" "GSM2230759 human3" "GSM2230760 human4" "GSM2230761 mouse1" "GSM2230762 mouse2"; do set -- $x; g $1 ${1}_${2}_umifm_counts.csv.gz baron; done
# Byrnes et al. 2018 (GSE101099): 10x v1, E12 / E14 (2 batches) / E17 mouse pancreas
for x in "GSM2699154 E14_B1" "GSM2699155 E14_B2" "GSM2699156 E12_B2" "GSM2699157 E17_B2"; do set -- $x; for s in .mtx.gz _barcodes.tsv.gz _genes.tsv.gz; do g $1 ${1}_${2}${s} byrnes; done; done
# Dilly et al. 2024 (GSE269313): snRNA-seq of 17 KPC tumours (vehicle, early MRTX1133, MRTX1133-resistant), Seurat objects
n=0; for x in 3323 3379 3395 3421L 3421S 3422 3441 3518 3587 3600 3716 3767 3777 3917 3920 3947 3975; do gsm=GSM$((8312881+n)); g $gsm ${gsm}_KPC_${x}_processed_snRNAseq.rds.gz dilly; n=$((n+1)); done
echo DONE
