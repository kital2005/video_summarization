#!/usr/bin/env bash
# Kịch bản chạy chính thức để lấy số liệu cho báo cáo (chạy từ thư mục gốc dự án).
#   bash experiments/run_official.sh [dataset] [epochs] [epochs_multirun]
# Mặc định: tvsum 100 30. Kết quả ghi vào outputs/official/ (đổi bằng biến ROOT).
set -e
export PYTHONUTF8=1   # Windows: in được tiếng Việt khi chuyển log ra file
DS=${1:-tvsum}
EP=${2:-100}
MULTI_EP=${3:-30}
ROOT=${ROOT:-outputs/official}

# Không trộn kết quả mới với lần chạy cũ
if [ -e "$ROOT/summary.csv" ]; then
  echo "Thư mục $ROOT đã có kết quả. Đổi tên nó hoặc chạy: ROOT=outputs/official2 bash experiments/run_official.sh"
  exit 1
fi
mkdir -p "$ROOT"

# Ghi lại phiên bản code đã sinh ra số liệu
{
  echo "date:    $(date '+%Y-%m-%d %H:%M:%S')"
  echo "commit:  $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "version: $(git describe --tags --always --dirty 2>/dev/null || echo unknown)"
  echo "dataset=$DS epochs=$EP multirun_epochs=$MULTI_EP pgl_epochs=${PGL_EP:-200} pgl_seeds=${PGL_SEEDS:-42}"
} > "$ROOT/official_run_info.txt"
cat "$ROOT/official_run_info.txt"

run() { python main.py dataset="$DS" output.root="$ROOT" "$@"; }

# 1) Baseline, 3 seed để tính trung bình ± độ lệch chuẩn (5 fold)
for SEED in 42 43 44; do run model=baseline seed=$SEED train.epochs=$EP; done

# 2) Đổi siêu tham số của model
run model=baseline model.hidden_dim=128 seed=42 train.epochs=$EP

# 3) Đổi tham số huấn luyện
run model=baseline train.lr=0.0005 train.epochs=$((EP / 2)) train.batch_size=4 seed=42

# 4) Đổi model, không sửa code
run model=mlp seed=42 train.epochs=$EP

# 5) Nhiều cấu hình một lần (chỉ fold 0 để minh hoạ, để bảng riêng tránh so nhầm với kết quả 5 fold)
python main.py --multirun dataset="$DS" output.root="$ROOT/multirun_fold0" model=baseline evaluation.fold=0 \
  train.epochs=$MULTI_EP train.lr=0.0001,0.0005,0.001 model.hidden_dim=128,256

# 6) Model từ repo công bố, chỉ chạy khi nhánh C đã được gộp
# Tham số gần repo gốc PGL-SUM (xem src/models/NOTES.md). Rất chậm trên CPU:
# mặc định chỉ 1 seed, muốn 3 seed thì đặt PGL_SEEDS="42 43 44".
PGL_EP=${PGL_EP:-200}
PGL_SEEDS=${PGL_SEEDS:-42}
if python -c "import sys; from src.models import list_models; sys.exit(0 if 'pgl_sum' in list_models() else 1)"; then
  for SEED in $PGL_SEEDS; do
    run model=pgl_sum seed=$SEED train.epochs=$PGL_EP train.lr=5e-5 train.weight_decay=1e-5 train.batch_size=40
  done
else
  echo "Chưa có model pgl_sum, bỏ qua bước 6."
fi

python scripts/aggregate_results.py --root "$ROOT"
echo "Xong. Bảng kết quả: $ROOT/summary.md"
