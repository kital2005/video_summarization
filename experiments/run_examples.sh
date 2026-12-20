#!/usr/bin/env bash
# Các kịch bản thử nghiệm mẫu theo đề bài (chạy từ thư mục gốc dự án).
# Đổi dataset=dummy thành dataset=tvsum khi đã có dữ liệu thật.
set -e
DS=${1:-tvsum}

# Thử nghiệm 1: baseline
python main.py dataset=$DS model=baseline seed=42

# Thử nghiệm 2: đổi siêu tham số của model
python main.py dataset=$DS model=baseline model.hidden_dim=128 seed=42

# Thử nghiệm 3: đổi tham số huấn luyện
python main.py dataset=$DS model=baseline train.lr=0.0005 train.epochs=50 train.batch_size=4 seed=42

# Thử nghiệm 4: đổi model (không sửa code)
python main.py dataset=$DS model=mlp seed=42

# Thử nghiệm 5: chạy nhiều cấu hình một lần
python main.py --multirun dataset=$DS model=baseline \
  train.lr=0.0001,0.0005,0.001 model.hidden_dim=128,256

# Bảng tổng hợp: outputs/summary.md và outputs/summary.csv
