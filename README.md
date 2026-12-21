# Khung thực nghiệm tóm tắt VIDEO (Bài 1)

Khung chương trình mô-đun để chạy và so sánh các mô hình tóm tắt video trên SumMe và TVSum,
điều khiển hoàn toàn bằng dòng lệnh (Hydra + YAML). Hiện chỉ dùng thông tin thị giác (VIDEO),
nhưng đã chừa sẵn chỗ cho nhánh TEXT ở các bài sau.

## 1. Cấu trúc thư mục và người phụ trách

| Thư mục / file | Nội dung | Phụ trách |
| --- | --- | --- |
| `main.py`, `configs/default.yaml`, `src/experiment.py` | CLI Hydra, vòng chạy một thí nghiệm | A |
| `src/utils/` | seed, logger, tạo thư mục `run_xxx`, tổng hợp kết quả | A |
| `experiments/`, `outputs/`, `scripts/` | kịch bản chạy, kết quả, công cụ phụ | A |
| `configs/dataset/`, `datasets/`, `src/data/` | đọc h5, chia 5-fold theo video | B |
| `src/evaluation/` | F1, Spearman, Kendall, knapsack, tạo video tóm tắt | B |
| `configs/model/`, `src/models/`, `src/training/`, `src/features/` | model, huấn luyện, loss | C |

## 2. Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q          # 6 test, chạy vài giây
```

Cài PyTorch theo hướng dẫn trên pytorch.org nếu muốn dùng GPU.

## 3. Chuẩn bị dữ liệu

Khung đọc file h5 đặc trưng GoogLeNet (pool5, 2 fps) theo định dạng phổ biến của các repo tóm tắt
video công bố (mỗi video là một group `video_1`, `video_2`, ... gồm `features`, `gtscore`,
`change_points`, `n_frames`, `n_frame_per_seg`, `picks`, `user_summary`, `video_name`).

```
datasets/tvsum/eccv16_dataset_tvsum_google_pool5.h5
datasets/tvsum/video/<video_name>.mp4        # tùy chọn, dùng để tạo video tóm tắt
datasets/summe/eccv16_dataset_summe_google_pool5.h5
```

Đường dẫn có thể đổi trong `configs/dataset/*.yaml` hoặc ghi đè bằng
`dataset.h5_path=... dataset.video_dir=...`. Chưa có dữ liệu thật thì kiểm tra khung bằng dữ liệu giả:

```bash
python scripts/make_dummy_data.py     # tạo datasets/dummy/ (h5 + video nhỏ)
python main.py dataset=dummy
```

Kết quả trên `dummy` chỉ để kiểm tra pipeline, không dùng để báo cáo.

## 4. Chạy thí nghiệm

Chạy từ thư mục gốc dự án:

```bash
# 1. Baseline trên TVSum
python main.py dataset=tvsum model=baseline seed=42

# 2. Đổi siêu tham số model
python main.py dataset=tvsum model=baseline model.hidden_dim=128 seed=42

# 3. Đổi tham số huấn luyện
python main.py dataset=tvsum model=baseline train.lr=0.0005 train.epochs=50 train.batch_size=4

# 4. Đổi model
python main.py dataset=tvsum model=mlp

# 5. Nhiều cấu hình một lần
python main.py --multirun dataset=tvsum model=baseline train.lr=0.0001,0.0005,0.001 model.hidden_dim=128,256
```

Các tham số thường dùng: `dataset`, `model`, `modality` (hiện chỉ `video`; `text` và `video_text`
báo lỗi "chưa triển khai"), `seed`, `device`, `train.lr`, `train.epochs`,
`train.batch_size`, `train.optimizer`, `train.loss`, `evaluation.budget` (mặc định 0.15),
`evaluation.folds`, `evaluation.fold` (-1 = chạy tất cả fold), `output.save_videos`.
Xem đầy đủ trong `configs/default.yaml`. `train.batch_size` là số video cho mỗi lần cập nhật
trọng số (cộng dồn gradient), vì mỗi video có độ dài khác nhau.

## 5. Kết quả mỗi lần chạy

Mỗi lần chạy tạo một thư mục riêng, không ghi đè lần trước:

```
outputs/<dataset>/<model>/run_001/
├── config.yaml            # cấu hình đầy đủ đã dùng
├── metrics.json           # F1, Spearman, Kendall (trung bình và từng fold), thời gian, số tham số,
│                          # phiên bản dữ liệu, seed, lr, batch size, epochs
├── predictions.npz        # điểm dự đoán của từng video (npz thay cho npy vì độ dài video khác nhau)
├── train_history.json     # loss theo epoch của từng fold
├── checkpoint_fold{k}.pth # trọng số model của từng fold
├── summary_videos/        # video tóm tắt (nếu có video gốc)
└── log.txt
```

Sau mỗi lần chạy, `outputs/summary.md` và `outputs/summary.csv` (bảng gộp theo dataset, model,
cấu hình) và `outputs/summary_runs.csv` (từng lần chạy) được cập nhật tự động. Cập nhật thủ công:
`python scripts/aggregate_results.py`.

## 6. Giao thức đánh giá

- 5-fold chia theo video. Cách chia được lưu một lần vào
  `datasets/<tên>/splits_5fold_seed42.json` rồi dùng lại, nên mọi model so sánh trên cùng fold.
  Có thể dùng file split của repo khác qua `dataset.split_file=...` (chấp nhận khóa `train/test`
  hoặc `train_keys/test_keys`).
- Tóm tắt: điểm theo phân đoạn -> nội suy về frame -> knapsack với ngân sách 15% độ dài video.
- F1: so với tóm tắt của từng người xem; TVSum lấy trung bình, SumMe lấy giá trị lớn nhất
  (`dataset.eval_metric`).
- Spearman, Kendall: giữa điểm dự đoán và `gtscore` trong file h5 (chỉ có điểm trung bình của
  người xem). Nếu cần tính theo từng người như bài báo gốc, phải đọc thêm điểm gốc của TVSum.
- Không chọn epoch hay siêu tham số dựa trên fold kiểm tra; huấn luyện đủ số epoch rồi đánh giá.

## 7. Thêm model mới (không sửa luồng dữ liệu và đánh giá)

1. Sao chép `src/models/_template.py` thành `src/models/ten_model.py`, đổi tên lớp.
2. Giữ đúng giao diện: `__init__(self, input_dim, **params)` và
   `forward(self, visual_features, text_features=None)` với đầu vào `(B, T, D)`, đầu ra `(B, T)`
   trong [0, 1]; gắn decorator `@register_model("ten_model")`.
3. Thêm `from . import ten_model  # noqa` vào `src/models/__init__.py`.
4. Tạo `configs/model/ten_model.yaml` với `name: ten_model` và các siêu tham số.
5. Chạy `python main.py dataset=tvsum model=ten_model`.

Với repo công bố (VASNet, DR-DSN, SUM-GAN, ...): dán model của repo vào file mới, bọc theo giao
diện trên. Nếu repo có cách huấn luyện riêng (ví dụ học tăng cường), viết thêm một trainer trong
`src/training/` và chọn qua cấu hình. Nếu repo khó cài hoặc phụ thuộc thư viện quá cũ, đổi sang
repo khác thay vì sửa môi trường quá một ngày.

## 8. Mở rộng sang VIDEO–TEXT

- Mẫu dữ liệu đã có sẵn khóa `text_features` (hiện là `None`) và `segment_metadata`.
- Model nhận tham số `text_features` nhưng bỏ qua; thêm nhánh TEXT chỉ cần điền
  `text_features` trong `src/data/dataset.py` và dùng nó trong model.
- `src/features/text_encoder.py` là chỗ để cài đặt bộ mã hóa văn bản (ví dụ RoBERTa).
- Không đặt cứng đầu vào model là `(T, 1024)`; luôn lấy `input_dim` từ dữ liệu.
- Tham số CLI `modality` đã có sẵn (`video`, `text`, `video_text`). Khi bổ sung nhánh TEXT, thêm
  `video_text` vào `SUPPORTED_MODALITIES` trong `src/experiment.py`; giá trị được ghi vào `metrics.json`.

## 9. Đã kiểm tra

Khung được chạy thử trên dữ liệu giả cùng định dạng h5: baseline 5-fold, đổi tham số CLI,
đổi model (`baseline` sang `mlp`), `--multirun`, tạo video tóm tắt mở được, bảng tổng hợp tự động.
Chưa chạy trên dữ liệu TVSum/SumMe thật và chưa tích hợp repo baseline công bố; hai việc này
thuộc phần của B (tải dữ liệu, chạy trên dữ liệu thật) và C (chọn và đưa repo vào khung).
