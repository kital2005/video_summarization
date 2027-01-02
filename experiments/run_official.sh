#!/usr/bin/env bash
# Chạy thí nghiệm chính thức. Trong mỗi nhóm chỉ đổi một giá trị so với baseline mặc định.
#   bash experiments/run_official.sh                 chạy tất cả các nhóm
#   bash experiments/run_official.sh lr hidden       chỉ chạy nhóm được chọn
#   SEEDS="42 43 44" bash experiments/run_official.sh tien_xu_ly
# Nhóm: tien_xu_ly, lr, hidden, mo_hinh, summe, pgl_goc. Chạy lại cùng lệnh thì bỏ qua các lần đã xong.
set -u
export PYTHONUTF8=1
cd "$(dirname "$0")/.." || exit 1
trap 'echo "Đã dừng. Chạy lại cùng lệnh để tiếp tục."; exit 130' INT

ROOT=${ROOT:-outputs/official_v3}
DEVICE=${DEVICE:-cpu}
SEEDS=${SEEDS:-42}
CODE="main.py src configs"
mkdir -p "$ROOT"
[ -e "$ROOT/commit.txt" ] || git rev-parse HEAD > "$ROOT/commit.txt"
touch "$ROOT/completed.txt"

if ! git diff --quiet "$(cat "$ROOT/commit.txt")" -- $CODE; then
  echo "Code khác với commit đã dùng trong $ROOT. Commit thay đổi rồi chạy với thư mục mới: ROOT=outputs/<tên mới>"
  exit 1
fi

failed=()

run() {
  if grep -qxF -- "$*" "$ROOT/completed.txt"; then
    echo "Bỏ qua (đã xong): $*"
    return
  fi
  echo "=== $(date '+%Y-%m-%d %H:%M:%S')  $*"
  if python main.py device="$DEVICE" "$@"; then
    echo "$*" >> "$ROOT/completed.txt"
  else
    failed+=("$*")
  fi
}

tvsum() { run output.root="$ROOT" dataset=tvsum evaluation.export_video=false "$@"; }

run_group() {
  case $1 in
    tien_xu_ly)
      for s in $SEEDS; do
        tvsum model=baseline seed="$s"
        for p in subsample smooth zscore minmax; do tvsum model=baseline seed="$s" preprocess=$p; done
      done ;;
    lr)
      for s in $SEEDS; do
        tvsum model=baseline seed="$s"
        for lr in 0.00005 0.0005; do tvsum model=baseline seed="$s" train.lr=$lr; done
      done ;;
    hidden)
      for s in $SEEDS; do
        tvsum model=baseline seed="$s"
        tvsum model=baseline seed="$s" model.hidden_dim=128
      done ;;
    mo_hinh)
      for m in baseline mlp pgl_sum; do
        for s in 42 43 44; do tvsum model=$m seed="$s"; done
      done ;;
    summe)
      run output.root="$ROOT" dataset=summe evaluation.export_video=true model=baseline seed=42 ;;
    pgl_goc)
      # cấu hình và cách chia của repo gốc, chỉ để đối chiếu nên lưu riêng
      run output.root="$ROOT/doi_chieu_pgl" dataset=tvsum evaluation.export_video=false model=pgl_sum seed=42 \
        dataset.split_file=datasets/tvsum/tvsum_splits.json evaluation.fold=0 \
        train.lr=0.00005 train.weight_decay=0.00001 train.batch_size=40 train.epochs=200 ;;
    *)
      echo "Không có nhóm '$1'. Chọn: tien_xu_ly, lr, hidden, mo_hinh, summe, pgl_goc"
      exit 1 ;;
  esac
}

[ $# -gt 0 ] || set -- tien_xu_ly lr hidden summe mo_hinh pgl_goc
for group in "$@"; do run_group "$group"; done

python scripts/aggregate_results.py --root "$ROOT"
if [ ${#failed[@]} -gt 0 ]; then
  echo "Các lần chạy bị lỗi:"
  printf '  %s\n' "${failed[@]}"
  exit 1
fi
echo "Xong. Bảng kết quả: $ROOT/summary.md"
