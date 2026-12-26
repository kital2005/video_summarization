# Tóm tắt video (Bài 1)

Khung chạy thí nghiệm tóm tắt video trên SumMe và TVSum bằng dòng lệnh (Hydra + YAML), dùng đặc trưng thị giác.

## Cấu trúc

| Thư mục / file | Nội dung | Phụ trách |
| --- | --- | --- |
| `main.py`, `src/experiment.py`, `src/utils/` | chạy thí nghiệm, lưu và tổng hợp kết quả | A |
| `experiments/`, `scripts/` | kịch bản chạy, công cụ phụ | A |
| `src/data/`, `src/evaluation/`, `datasets/` | đọc dữ liệu, chia fold, độ đo, video tóm tắt | B |
| `src/models/`, `src/training/`, `src/features/` | model và huấn luyện | C |
| `configs/` | cấu hình | chung |

## Cài đặt

Cần Python 3.10 - 3.12 và Git.

```bash
python -m venv .venv
source .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
```

Trên Windows, nếu `import torch` báo lỗi DLL thì cài [Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe).
Khi ghi log ra file (`| tee`), đặt `export PYTHONUTF8=1`.

## Dữ liệu

File h5 và video không đưa lên git.

- TVSum: chép `eccv16_dataset_tvsum_google_pool5.h5` (từ [PGL-SUM](https://github.com/mpalaourg/PGL-SUM), `data/TVSum`)
  vào `datasets/tvsum/`. Muốn xuất video thì tải video theo [yalesong/tvsum](https://github.com/yalesong/tvsum),
  chép vào `datasets/tvsum/video/` rồi chạy `python src/data/map_videos.py`.
- SumMe: chép `eccv16_dataset_summe_google_pool5.h5` vào `datasets/summe/`, video từ
  [SumMe.zip](https://data.vision.ee.ethz.ch/cvl/SumMe/SumMe.zip) vào `datasets/summe/video/`.

Chưa có dữ liệu thật thì thử bằng dữ liệu giả:

```bash
python scripts/make_dummy_data.py
python main.py dataset=dummy
```

## Chạy

```bash
python main.py dataset=tvsum model=baseline seed=42
python main.py dataset=tvsum model=baseline train.lr=0.0005 train.epochs=50 train.batch_size=4
python main.py dataset=tvsum model=mlp
python main.py dataset=summe model=baseline train.epochs=40 evaluation.export_video=true
python main.py --multirun dataset=tvsum train.lr=0.0001,0.0005,0.001 model.hidden_dim=128,256
python main.py dataset=tvsum model=pgl_sum train.lr=5e-5 train.weight_decay=1e-5 train.epochs=200 train.batch_size=40
bash experiments/run_official.sh   # cả bộ thí nghiệm, khoảng 6,5 - 8 giờ trên CPU
```

Model có sẵn: `baseline` (BiLSTM), `mlp`, `pgl_sum`. Các tham số khác xem trong `configs/`.

## Kết quả

Mỗi lần chạy có một thư mục riêng `outputs/<dataset>/<model>/`, tên gồm dataset, model, số epoch, seed,
tham số đã đổi và ngày giờ, ví dụ `summe_baseline_ep40_s42_1224_1210`. Trong đó có `config.yaml`,
`metrics.json`, `predictions.npz`, `train_history.json`, checkpoint từng fold, `log.txt` và `summary_videos/`.

Bảng tổng hợp `outputs/summary.md`, `summary.csv`, `summary_runs.csv` được cập nhật sau mỗi lần chạy.
Số liệu nhóm đã chạy: [docs/results.md](docs/results.md).

## Đánh giá

- 5-fold theo video, seed 42 (`splits_5fold_seed42.json`), dùng chung cho mọi model.
- Tóm tắt: knapsack, tối đa 15% độ dài video.
- F1 so với từng người xem (TVSum lấy trung bình, SumMe lấy lớn nhất). Spearman, Kendall so với `gtscore`.
- `tvsum_splits.json` là cách chia của PGL-SUM, chỉ dùng để đối chiếu với repo gốc.

## Thêm model

1. Sao chép `src/models/_template.py` thành `src/models/ten_model.py`.
2. Giữ giao diện `__init__(self, input_dim, **params)` và `forward(self, visual_features, text_features=None)`,
   đầu vào `(B, T, D)`, đầu ra `(B, T)` trong [0, 1]; gắn `@register_model("ten_model")`.
3. Thêm `from . import ten_model  # noqa: F401` vào `src/models/__init__.py`.
4. Tạo `configs/model/ten_model.yaml` với `name: ten_model` và các tham số của `__init__`.
5. Chạy `python main.py dataset=dummy model=ten_model train.epochs=2` để thử.

Ví dụ model nhỏ: `src/models/linear.py` ở nhánh `test/add-linear-model`.

## Phần TEXT

Chưa làm. Đã chừa `text_features` trong dữ liệu và model, `src/features/text_encoder.py` và tham số `modality`.

Tham số cho các bài sau (`representation`, `alignment`, `fusion`, `temporal`, `distillation`, `selection`, `loss_weights`) đã khai báo trong `configs/default.yaml` ở trạng thái tắt; bật lên sẽ báo chưa triển khai.
