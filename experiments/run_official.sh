#!/usr/bin/env bash
# Chạy bộ thí nghiệm chính: bash experiments/run_official.sh [dataset] [epochs] [epochs_multirun]
set -e
export PYTHONUTF8=1
DS=${1:-tvsum}
EP=${2:-100}
MULTI_EP=${3:-30}
ROOT=${ROOT:-outputs/official}

if [ -e "$ROOT/summary.csv" ]; then
  echo "Thư mục $ROOT đã có kết quả. Đổi tên nó hoặc chạy: ROOT=outputs/official2 bash experiments/run_official.sh"
  exit 1
fi
mkdir -p "$ROOT"

{
  echo "date:    $(date '+%Y-%m-%d %H:%M:%S')"
  echo "commit:  $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "version: $(git describe --tags --always --dirty 2>/dev/null || echo unknown)"
  echo "dataset=$DS epochs=$EP multirun_epochs=$MULTI_EP pgl_epochs=${PGL_EP:-200} pgl_seeds=${PGL_SEEDS:-42}"
} > "$ROOT/official_run_info.txt"
cat "$ROOT/official_run_info.txt"

run() { python main.py dataset="$DS" output.root="$ROOT" "$@"; }

for SEED in 42 43 44; do run model=baseline seed=$SEED train.epochs=$EP; done

run model=baseline model.hidden_dim=128 seed=42 train.epochs=$EP

run model=baseline train.lr=0.0005 train.epochs=$((EP / 2)) train.batch_size=4 seed=42

run model=mlp seed=42 train.epochs=$EP

# multirun chỉ chạy fold 0, để bảng riêng
python main.py --multirun dataset="$DS" output.root="$ROOT/multirun_fold0" model=baseline evaluation.fold=0 \
  train.epochs=$MULTI_EP train.lr=0.0001,0.0005,0.001 model.hidden_dim=128,256

PGL_EP=${PGL_EP:-200}
PGL_SEEDS=${PGL_SEEDS:-42}
if python -c "import sys; from src.models import list_models; sys.exit(0 if 'pgl_sum' in list_models() else 1)"; then
  for SEED in $PGL_SEEDS; do
    run model=pgl_sum seed=$SEED train.epochs=$PGL_EP train.lr=5e-5 train.weight_decay=1e-5 train.batch_size=40
  done
else
  echo "Chưa có model pgl_sum, bỏ qua."
fi

python scripts/aggregate_results.py --root "$ROOT"
echo "Xong. Bảng kết quả: $ROOT/summary.md"
