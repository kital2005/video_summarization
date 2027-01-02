# Tóm tắt video (Bài 1)

Khung chạy thí nghiệm tóm tắt video trên SumMe và TVSum bằng dòng lệnh (Hydra + YAML), dùng đặc trưng thị giác.

## Cấu trúc

| Thư mục / file | Nội dung |
| --- | --- |
| `main.py`, `src/experiment.py`, `src/utils/` | chạy thí nghiệm, lưu và tổng hợp kết quả |
| `configs/` | cấu hình |
| `src/data/`, `datasets/` | đọc dữ liệu, tiền xử lý, chia fold |
| `src/features/`, `src/models/`, `src/training/` | đặc trưng, model, huấn luyện |
| `src/evaluation/` | độ đo, video tóm tắt |
| `experiments/`, `scripts/` | kịch bản chạy, công cụ phụ |

## Cài đặt

Cần Python 3.12 và Git.

```bash
git clone https://github.com/kital2005/video_summarization.git
cd video_summarization
python -m venv .venv
```

Kích hoạt môi trường, chọn đúng dòng theo cửa sổ lệnh đang dùng:

| Cửa sổ lệnh | Lệnh |
| --- | --- |
| Git Bash | `source .venv/Scripts/activate` |
| PowerShell | `.venv\Scripts\Activate.ps1` |
| Linux, macOS | `source .venv/bin/activate` |

PowerShell báo không cho chạy script thì gõ trước: `Set-ExecutionPolicy -Scope Process Bypass`.

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

Đã chạy thử trên Windows với Python 3.12.5, torch 2.16.0, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, h5py 3.16.0, hydra-core 1.3.8,
omegaconf 2.3.1, opencv-python-headless 5.1.0.95, imageio-ffmpeg 0.8.2. Máy không có GPU phù hợp thì thêm `device=cpu` vào lệnh chạy.

## Dữ liệu

File h5 lấy từ [PGL-SUM](https://github.com/mpalaourg/PGL-SUM) (thư mục `data/`), không đưa lên git.

| File | Đặt vào |
| --- | --- |
| `eccv16_dataset_tvsum_google_pool5.h5` | `datasets/tvsum/` |
| `eccv16_dataset_summe_google_pool5.h5` | `datasets/summe/` |

Có file h5 là huấn luyện và đánh giá được. Chưa có thì thử bằng dữ liệu giả:

```bash
python scripts/make_dummy_data.py
python main.py dataset=dummy
```

### Đưa video vào để xuất video tóm tắt

Chương trình tìm video gốc theo tên video trong file h5, nhận đuôi `.mp4`, `.avi`, `.mkv`, `.webm`, `.mov`.

**SumMe**

1. Tải và giải nén [SumMe.zip](https://data.vision.ee.ethz.ch/cvl/SumMe/SumMe.zip).
2. Chép các file video vào `datasets/summe/video/`, giữ nguyên tên, ví dụ `Cockpit_Landing.mp4`.

**TVSum**

1. Tải `tvsum50_ver_1_1.tgz` theo hướng dẫn ở [yalesong/tvsum](https://github.com/yalesong/tvsum) và giải nén.
2. Chép video vào `datasets/tvsum/video/`.
3. Đổi tên theo khóa trong h5:
   - đủ 50 video: chạy `python src/data/map_videos.py`;
   - chỉ có vài video: tự đổi tên theo `datasets/tvsum/video_map.json`, ví dụ `3eYKfiOEJNs.mp4` thành `video_14.mp4`.

**Chạy và lấy kết quả**

```bash
python main.py dataset=summe model=baseline output.max_videos_per_fold=5
```

Video tóm tắt (có tiếng nếu video gốc có tiếng) nằm trong `summary_videos/` của thư mục kết quả. Mỗi video chỉ được tóm tắt ở
fold mà nó thuộc phần test. `output.max_videos_per_fold` là số video tối đa xuất ở mỗi fold, mặc định 2.

Chương trình chỉ nhận video thuộc SumMe và TVSum, vì video cần có đặc trưng và phân đoạn trong file h5.

## Chạy

```bash
python main.py dataset=tvsum model=baseline seed=42
python main.py dataset=tvsum model=mlp train.lr=0.0005 train.epochs=50 train.batch_size=4
python main.py dataset=tvsum model=pgl_sum train.lr=5e-5 train.weight_decay=1e-5 train.epochs=200 train.batch_size=40
python main.py dataset=summe model=baseline train.epochs=40 evaluation.export_video=true
python main.py dataset=tvsum model=baseline evaluation.folds=10   # 10 fold thay cho 5 fold
python main.py dataset=tvsum model=baseline preprocess=smooth preprocess.window=7
python main.py dataset=tvsum model=baseline train.early_stopping.enabled=true train.early_stopping.patience=10
python main.py --multirun dataset=tvsum preprocess=none,subsample,smooth,zscore,minmax
python main.py --multirun dataset=tvsum train.lr=0.0001,0.0005,0.001 model.hidden_dim=128,256
```

Model có sẵn: `baseline` (BiLSTM), `mlp`, `pgl_sum`. Danh sách đầy đủ 63 tham số và ý nghĩa: [docs/parameters.md](docs/parameters.md).

### Thí nghiệm chính thức

```bash
bash experiments/run_official.sh                 # tất cả các nhóm, khoảng 11 - 13 giờ trên CPU
bash experiments/run_official.sh lr hidden       # chỉ chạy nhóm được chọn
SEEDS="42 43 44" bash experiments/run_official.sh   # mọi bảng TVSum chạy 3 seed, khoảng 19 giờ
```

Trong mỗi nhóm chỉ đổi một giá trị, các giá trị còn lại giữ như mặc định (batch size 8, lr 1e-4, 100 epoch, weight decay 0, 5 fold).

| Nhóm | Giá trị thay đổi |
| --- | --- |
| `tien_xu_ly` | `preprocess`: none, subsample, smooth, zscore, minmax |
| `lr` | `train.lr`: 5e-5, 1e-4, 5e-4 |
| `hidden` | `model.hidden_dim`: 128, 256 |
| `mo_hinh` | `model`: baseline, mlp, pgl_sum (seed 42, 43, 44) |
| `summe` | baseline trên SumMe, xuất video tóm tắt |
| `pgl_goc` | pgl_sum theo cấu hình và cách chia của repo gốc, chỉ để đối chiếu |

Kết quả nằm trong `outputs/official_v3`. Dừng giữa chừng thì chạy lại cùng lệnh, những lần đã xong sẽ được bỏ qua.

## Tiền xử lý

Chọn bằng `preprocess=<tên>`. Mọi cách đều tính riêng trên từng video nên không làm rò rỉ dữ liệu giữa train và test.

| Tên | Cách làm | Tham số |
| --- | --- | --- |
| `none` | giữ nguyên đặc trưng trong h5 (mặc định) | |
| `subsample` | lấy mẫu thưa hơn theo thời gian | `preprocess.stride` (2) |
| `smooth` | trung bình trượt theo thời gian | `preprocess.window` (5, số lẻ) |
| `zscore` | đưa từng chiều về trung bình 0, độ lệch chuẩn 1 | |
| `minmax` | đưa từng chiều về [0, 1] | |

Đặc trưng trong h5 đã được lấy mẫu mỗi 15 khung hình, trích bằng GoogLeNet và chuẩn hóa L2 sẵn. Với `subsample`, điểm dự đoán
được trải lại về đủ độ dài ban đầu trước khi đánh giá. Thêm cách mới: viết lớp trong `src/data/preprocessing.py`, gắn
`@register_preprocessor("ten")` và tạo `configs/preprocess/ten.yaml`.

## Early stopping

Mặc định tắt. Khi bật, chương trình tách một phần video train làm validation (không dùng video test), dừng khi loss validation
không giảm sau `patience` epoch và dùng lại trọng số của epoch tốt nhất.

| Tham số `train.early_stopping.*` | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `enabled` | `false` | bật hoặc tắt |
| `patience` | 10 | số epoch chờ trước khi dừng |
| `min_delta` | 0.0 | mức giảm tối thiểu để tính là tốt hơn |
| `val_ratio` | 0.2 | phần video train dùng làm validation |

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

Phần TEXT và chưng cất tri thức (`distillation.*`) chưa làm; đặt tham số khác giá trị mặc định thì chương trình báo lỗi. Đã chừa `text_features`, `src/features/text_encoder.py`, tham số `modality` và các tham số cho bài sau trong `configs/default.yaml` (đang tắt).
