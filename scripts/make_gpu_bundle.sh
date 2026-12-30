#!/bin/sh
# Pack code + data for ctvsum_supervised.py on Kaggle / Colab.
#   sh scripts/make_gpu_bundle.sh                 -> gpu_bundle/ctvsum_code.zip, gpu_bundle/ctvsum_data.zip (all 4 datasets)
#   sh scripts/make_gpu_bundle.sh mosu videoxum   -> data zip with only these datasets
# Upload both zips as two Kaggle datasets (Kaggle unzips them), or copy them to Google Drive for Colab.
set -e
cd "$(dirname "$0")/.."
NAMES=${*:-"tvsum summe mosu videoxum"}
OUT=gpu_bundle
rm -rf "$OUT" && mkdir -p "$OUT/code" "$OUT/data/splits"
cp ctvsum_supervised.py attention.py modules.py vsum_tools.py knapsack.py notebooks/ctvsum_supervised_kaggle.ipynb \
   experiments/mosu_official.py data_prep/fetch_mosu_official.py notebooks/ctvsum_mosu_official_colab.ipynb "$OUT/code/"
for n in $NAMES; do
  case $n in
    tvsum|summe) files="google_pool5 cap-mpnet-qwen" ;;
    mosu)        files="clip roberta" ;;
    videoxum)    files="clip" ;;
  esac
  for f in $files; do ln "data/interim/eccv16_dataset_${n}_${f}.h5" "$OUT/data/" 2>/dev/null ||
                      cp "data/interim/eccv16_dataset_${n}_${f}.h5" "$OUT/data/"; done
  cp "data/interim/splits/${n}_splits.json" "$OUT/data/splits/"
done
(cd "$OUT/code" && zip -qr ../ctvsum_code.zip .)
(cd "$OUT/data" && zip -qr -0 ../ctvsum_data.zip .)      # -0: features do not compress, store is faster
rm -rf "$OUT/code" "$OUT/data"
ls -lh "$OUT"
