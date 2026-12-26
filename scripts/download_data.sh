#!/usr/bin/env bash
# Print download instructions (and optionally fetch public datasets) for ST-SDERec.
#
# Usage:
#   bash scripts/download_data.sh            # print sources & expected files
#   bash scripts/download_data.sh ml20m      # additionally try to download MovieLens-20M
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data/raw}"
mkdir -p "${DATA_ROOT}"

print_info() {
  cat <<'EOF'
ST-SDERec datasets (see data/README.md for preprocessing commands):

  kuairec   https://kuairec.com/                                     -> data/raw/kuairec/big_matrix.csv
  wechat    https://algo.weixin.qq.com/                              -> data/raw/wechat/interactions.csv
  taobao    https://tianchi.aliyun.com/dataset/649                   -> data/raw/taobao/UserBehavior.csv
  ijcai     https://tianchi.aliyun.com/dataset/42                    -> data/raw/ijcai/interactions.csv
  yelp      https://business.yelp.com/data/resources/open-dataset/   -> data/raw/yelp/{review,user,business}.json
  ciao      https://service.tib.eu/ldmservice/dataset/ciao           -> data/raw/ciao/{ratings,trust}.csv
  epinions  https://www.kaggle.com/datasets/masoud3/epinions-trust-network -> data/raw/epinions/{ratings,trust}.csv
  ml20m     https://grouplens.org/datasets/movielens/20m/            -> data/raw/ml20m/{ratings,movies}.csv

Several sources require login / license acceptance. Download them manually and
place the extracted files under ${DATA_ROOT}/<dataset>/.
EOF
}

download_ml20m() {
  local out="${DATA_ROOT}/ml20m"
  mkdir -p "${out}"
  echo "[download] MovieLens-20M -> ${out}"
  curl -L -o "${out}/ml-20m.zip" "https://files.grouplens.org/datasets/movielens/ml-20m.zip"
  unzip -o -q "${out}/ml-20m.zip" -d "${out}"
  echo "[download] done. Files are in ${out}/ml-20m/"
}

case "${1:-info}" in
  info) print_info ;;
  ml20m) download_ml20m ;;
  *) print_info ;;
esac
