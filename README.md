# Tóm tắt video (Bài 1)

Khung chạy thí nghiệm tóm tắt video trên SumMe và TVSum bằng dòng lệnh (Hydra + YAML), dùng đặc trưng thị giác.

## Cấu trúc

| Thư mục / file | Nội dung |
| --- | --- |
| `main.py`, `src/experiment.py`, `src/utils/` | chạy thí nghiệm, lưu và tổng hợp kết quả |
| `configs/` | cấu hình |
| `src/data/`, `datasets/` | đọc dữ liệu, chia fold |
| `src/features/`, `src/models/`, `src/training/` | đặc trưng, model, huấn luyện |
| `src/evaluation/` | độ đo, video tóm tắt |
| `experiments/`, `scripts/` | kịch bản chạy, công cụ phụ |

## Cài đặt

Cần Python 3.10 - 3.12 và Git.

```bash
python -m venv .venv
source .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
```

## Dữ liệu

File h5 lấy từ [PGL-SUM](https://github.com/mpalaourg/PGL-SUM) (thư mục `data/`), không đưa lên git.

| Dữ liệu | Đặt vào |
| --- | --- |
| `eccv16_dataset_tvsum_google_pool5.h5` | `datasets/tvsum/` |
| `eccv16_dataset_summe_google_pool5.h5` | `datasets/summe/` |
| Video SumMe ([SumMe.zip](https://data.vision.ee.ethz.ch/cvl/SumMe/SumMe.zip)) | `datasets/summe/video/` |
| Video TVSum ([yalesong/tvsum](https://github.com/yalesong/tvsum)), rồi chạy `python src/data/map_videos.py` | `datasets/tvsum/video/` |

Video chỉ cần khi muốn xuất video tóm tắt. Chưa có dữ liệu thì thử bằng dữ liệu giả:

```bash
python scripts/make_dummy_data.py
python main.py dataset=dummy
```

## Chạy

```bash
python main.py dataset=tvsum model=baseline seed=42
python main.py dataset=tvsum model=mlp train.lr=0.0005 train.epochs=50 train.batch_size=4
python main.py dataset=tvsum model=pgl_sum train.lr=5e-5 train.weight_decay=1e-5 train.epochs=200 train.batch_size=40
python main.py dataset=summe model=baseline train.epochs=40 evaluation.export_video=true
python main.py dataset=tvsum model=baseline evaluation.folds=10   # 10 fold thay cho 5 fold
python main.py --multirun dataset=tvsum train.lr=0.0001,0.0005,0.001 model.hidden_dim=128,256
bash experiments/run_official.sh   # toàn bộ thí nghiệm, 6,5 - 8 giờ trên CPU
```

Model có sẵn: `baseline` (BiLSTM), `mlp`, `pgl_sum`. Các tham số khác xem trong `configs/`.

## Kết quả

Mỗi lần chạy có thư mục riêng `outputs/<dataset>/<model>/<tên run>_<trạng thái>/`, ví dụ `summe_baseline_ep40_s42_1224_1210_done`.

| Đuôi tên thư mục | Ý nghĩa |
| --- | --- |
| `_running` | đang chạy; nếu không còn chạy mà vẫn có đuôi này thì chương trình đã bị tắt đột ngột |
| `_done` | đã chạy xong |
| `_interrupted` | bị dừng bằng Ctrl+C |
| `_failed` | gặp lỗi, xem `error` trong `status.json` |

Đừng mở file trong thư mục khi chương trình sắp kết thúc: Windows sẽ không cho đổi tên, khi đó xem trạng thái trong `status.json`.

Trong mỗi thư mục có:

| File | Nội dung |
| --- | --- |
| `status.json` | trạng thái lần chạy, giờ bắt đầu, giờ kết thúc, các fold đã xong |
| `log.txt` | nhật ký, mỗi dòng có ngày giờ |
| `config.yaml` | toàn bộ cấu hình đã dùng |
| `metrics_fold{k}.json` | kết quả của từng fold, ghi ngay khi fold đó xong (5 fold có 5 file) |
| `metrics.json` | kết quả trung bình các fold, chỉ có khi chạy xong |
| `checkpoint_fold{k}.pth` | trọng số model của từng fold |
| `predictions.npz`, `train_history.json` | điểm dự đoán của từng video, loss theo epoch |
| `summary_videos/` | video tóm tắt, khi có video gốc |

Bảng tổng hợp `outputs/summary.md` và `summary.csv` tự cập nhật sau mỗi lần chạy. Chỉ những lần chạy cùng cấu hình,
khác seed mới được gộp thành một dòng.
Số liệu nhóm đã chạy: [docs/results.md](docs/results.md).

## Đánh giá

- 5-fold theo video, seed 42, dùng chung cho mọi model.
- Trước khi huấn luyện, chương trình kiểm tra file chia fold: dừng nếu có video vừa train vừa test, cảnh báo nếu có video
  không được kiểm tra hoặc được kiểm tra nhiều lần.
- Tóm tắt bằng knapsack, tối đa 15% độ dài video.
- F1 so với từng người xem (TVSum lấy trung bình, SumMe lấy lớn nhất). Spearman, Kendall so với `gtscore`.

## Thêm model

1. Sao chép `src/models/_template.py` thành `src/models/ten_model.py`.
2. Giữ giao diện `__init__(self, input_dim, **params)` và `forward(self, visual_features, text_features=None)`,
   đầu vào `(B, T, D)`, đầu ra `(B, T)` trong [0, 1]; gắn `@register_model("ten_model")`.
3. Thêm `from . import ten_model  # noqa: F401` vào `src/models/__init__.py`.
4. Tạo `configs/model/ten_model.yaml` với `name: ten_model` và các tham số của `__init__`.
5. Chạy `python main.py dataset=dummy model=ten_model train.epochs=2` để thử.

## Mở rộng

Phần TEXT chưa làm. Đã chừa `text_features`, `src/features/text_encoder.py`, tham số `modality` và các tham số cho bài sau trong `configs/default.yaml` (đang tắt).
