#!/bin/bash
set -euo pipefail
mkdir -p raw logs source artifacts results figures
get_file(){
 if [ ! -s "$2" ]; then
  curl -fLsS --retry 4 -C - "$1" -o "$2.part"
  mv "$2.part" "$2"
 fi
}
get_file 'https://huggingface.co/WangGuangyuLab/Loki/resolve/8e08d3a131428feed2341167084d7b15c143a2a7/checkpoint.pt' raw/checkpoint.pt
get_file 'https://dl.dropboxusercontent.com/s/f4wcvtdq428y73p/Human_DLPFC_Visium_processedData_sce_scran_spatialLIBD.Rdata' raw/sce.Rdata
for f in utils.py preprocess.py; do get_file "https://raw.githubusercontent.com/GuangyuWangLab2021/Loki/c6d3eed94dc18c5c19a10120828578d5a09d5347/src/loki/$f" source/$f; done
test -s raw/housekeeping_genes.csv || python housekeeping.py
bash images.sh
sha256sum -c inputs.sha256
