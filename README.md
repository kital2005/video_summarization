# Khung thực nghiệm tóm tắt VIDEO (Bài 1)

Khung chương trình mô-đun để chạy và so sánh các mô hình tóm tắt video trên SumMe và TVSum,
điều khiển hoàn toàn bằng dòng lệnh (Hydra + YAML). Hiện chỉ dùng thông tin thị giác (VIDEO),
nhưng đã chừa sẵn chỗ cho nhánh TEXT ở các bài sau.

## 1. Cấu trúc thư mục và người phụ trách

| Thư mục / file | Nội dung | Phụ trách |
| --- | --- | --- |
| `main.py`, `configs/default.yaml`, `src/experiment.py` | CLI Hydra, vòng chạy một thí nghiệm | A |
| `src/utils/` | seed, logger, tạo thư mục kết quả, tổng hợp kết quả | A |
| `experiments/`, `outputs/`, `scripts/` | kịch bản chạy, kết quả, công cụ phụ | A |
| `configs/dataset/`, `datasets/`, `src/data/` | đọc h5, chia 5-fold theo video | B |
| `src/evaluation/` | F1, Spearman, Kendall, knapsack, tạo video tóm tắt | B |
| `configs/model/`, `src/models/`, `src/training/`, `src/features/` | model, huấn luyện, loss | C |

## 2. Cài đặt

Yêu cầu: Python 3.10 – 3.12 (khuyến nghị 3.11 hoặc 3.12), Git.

```bash
python -m venv .venv
source .venv/bin/activate          # Git Bash trên Windows: source .venv/Scripts/activate
                                   # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests -q          # chạy khoảng 30 giây, kết quả đúng: tất cả test passed
```

Cài PyTorch theo hướng dẫn trên pytorch.org nếu muốn dùng GPU. Bản CPU (cài sẵn cùng `requirements.txt`)
đủ để chạy khung và dữ liệu giả.

Lỗi thường gặp trên Windows:

- `Python was not found`: chưa cài Python hoặc quên tick "Add python.exe to PATH" khi cài. Cài lại từ
  python.org rồi mở lại terminal.
- `ImportError: DLL load failed while importing _C` khi `import torch`, kèm dòng "Microsoft Visual C++
  Redistributable is not installed": cài bản x64 tại https://aka.ms/vs/17/release/vc_redist.x64.exe rồi
  mở lại terminal.
- Không nên để dự án trong thư mục đồng bộ OneDrive (đường dẫn có dấu, file bị khóa khi đồng bộ).

## 3. Chuẩn bị dữ liệu

Khung đọc file h5 đặc trưng GoogLeNet (pool5, lấy mẫu mỗi 15 khung) theo định dạng phổ biến: mỗi video
là một group `video_1`, `video_2`, ... gồm `features`, `gtscore`, `change_points`, `n_frames`,
`n_frame_per_seg`, `picks`, `user_summary` (`video_name` có thể không có, như TVSum).

1. Lấy `eccv16_dataset_tvsum_google_pool5.h5` (trong `data/TVSum` của https://github.com/mpalaourg/PGL-SUM,
   nén .rar) và chép vào `datasets/tvsum/`.
2. (Tùy chọn, để tạo video tóm tắt) Tải `tvsum50_ver_1_1.tgz` theo https://github.com/yalesong/tvsum,
   chép 50 file mp4 vào `datasets/tvsum/video/`, rồi chạy `python src/data/map_videos.py` để đổi tên
   theo khóa h5. Chi tiết: `datasets/tvsum/README.md`.

File h5 và video không đưa lên git. SumMe: chép `eccv16_dataset_summe_google_pool5.h5` (trong `data/SumMe` của PGL-SUM) vào `datasets/summe/`;
để tạo video tóm tắt, tải https://data.vision.ee.ethz.ch/cvl/SumMe/SumMe.zip và chép 25 file mp4 vào
`datasets/summe/video/` (giữ nguyên tên). Chạy: `python main.py dataset=summe`.

Chưa có dữ liệu thật thì kiểm tra khung bằng dữ liệu giả:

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

# 6. Model từ repo công bố (PGL-SUM), tham số gần repo gốc; rất chậm trên CPU
python main.py dataset=tvsum model=pgl_sum train.lr=5e-5 train.weight_decay=1e-5 train.epochs=200 train.batch_size=40
```

Chạy trọn bộ thí nghiệm trong một lệnh (kết quả ở `outputs/official/`, ghi kèm mã commit):

```bash
bash experiments/run_official.sh
```

Trên laptop CPU kịch bản này mất khoảng 6,5–8 giờ, riêng PGL-SUM khoảng 3,5–4 giờ. Kết quả đã chạy: `docs/results.md`.

Các tham số thường dùng: `dataset`, `model`, `modality` (hiện chỉ `video`; `text` và `video_text`
báo lỗi "chưa triển khai"), `seed`, `device`, `train.lr`, `train.epochs`,
`train.batch_size`, `train.optimizer`, `train.loss`, `evaluation.budget` (mặc định 0.15),
`evaluation.folds`, `evaluation.fold` (-1 = chạy tất cả fold), `evaluation.export_video`, `output.save_videos`.
Xem đầy đủ trong `configs/default.yaml`. `train.batch_size` là số video cho mỗi lần cập nhật
trọng số (cộng dồn gradient), vì mỗi video có độ dài khác nhau.

## 5. Kết quả mỗi lần chạy

Mỗi lần chạy tạo một thư mục riêng, không ghi đè lần trước. Tên thư mục gồm dataset, model, số
epoch, seed, các tham số `train.*`/`model.*`/`evaluation.*` đã đổi trên dòng lệnh và ngày giờ chạy:

```
python main.py dataset=summe model=baseline train.epochs=40 seed=42
  -> outputs/summe/baseline/summe_baseline_ep40_s42_1224_1210/
python main.py train.lr=0.0005 train.batch_size=4
  -> outputs/tvsum/baseline/tvsum_baseline_ep100_s42_lr0.0005_bs4_1224_1215/
```

Trùng tên trong cùng một phút thì thêm hậu tố `_2`, `_3`.

```
outputs/<dataset>/<model>/<dataset>_<model>_ep<epochs>_s<seed>[_tham số đã đổi]_<MMDD>_<HHMM>/
├── config.yaml            # cấu hình đầy đủ đã dùng
├── metrics.json           # F1, Spearman, Kendall (trung bình và từng fold), thời gian, số tham số,
│                          # phiên bản dữ liệu, seed, lr, batch size, epochs
├── predictions.npz        # điểm dự đoán của từng video (npz thay cho npy vì độ dài video khác nhau)
├── train_history.json     # loss theo epoch của từng fold
├── checkpoint_fold{k}.pth # trọng số model của từng fold
├── summary_videos/        # video tóm tắt (nếu có video gốc)
└── log.txt
```

Sau mỗi lần chạy, `outputs/summary.md` và `outputs/summary.csv` (bảng gộp theo model, dataset,
cấu hình) và `outputs/summary_runs.csv` (từng lần chạy) được cập nhật tự động. Cập nhật thủ công:
`python scripts/aggregate_results.py`.

Các cột của bảng: `Model`, `Dataset`, `F1 (%)`, `Spearman`, `Kendall` (đúng mẫu của đề), `Coverage (%)`,
`Budget (%)` (ngân sách tóm tắt; các lần chạy khác ngân sách nằm ở dòng riêng), rồi số lần chạy (`runs`, nhiều lần cùng cấu hình thì hiện trung bình ± độ lệch chuẩn) và các tham số
cấu hình. `Coverage` là tỷ lệ độ dài video tóm tắt so với video gốc (trung bình các fold), dùng để
kiểm tra tóm tắt có tuân thủ ngân sách `evaluation.budget`. Vì chọn phân đoạn bằng knapsack nên coverage
nhỏ hơn hoặc bằng ngân sách (ví dụ ngân sách 15% thì coverage xấp xỉ 12–15%). Giá trị này cũng nằm trong
`metrics.json` (trường `coverage`).

## 6. Giao thức đánh giá

- 5-fold chia theo video (mỗi video được kiểm tra đúng một lần), seed 42. Cách chia lưu ở
  `datasets/tvsum/splits_5fold_seed42.json` và dùng chung cho mọi model.
- `tvsum_splits.json` (5 lần chia ngẫu nhiên của PGL-SUM, không phải 5-fold) chỉ dùng khi đối chiếu với repo gốc:
  `dataset.split_file=datasets/tvsum/tvsum_splits.json`.
- Tóm tắt: điểm khung lấy mẫu -> gán cho các khung gốc -> điểm đoạn -> knapsack tối đa 15% độ dài.
- F1: so với tóm tắt của từng người xem; TVSum lấy trung bình, SumMe lấy giá trị lớn nhất
  (`dataset.eval_metric`).
- Spearman, Kendall: giữa điểm dự đoán và `gtscore` (điểm trung bình của người xem).
- Không chọn epoch hay siêu tham số dựa trên tập test; huấn luyện đủ số epoch rồi đánh giá.

## 7. Thêm model mới (không sửa luồng dữ liệu và đánh giá)

Chỉ cần thêm file trong `src/models/` và `configs/model/`; không sửa `src/data/` hay `src/evaluation/`.
Ví dụ thật: `src/models/linear.py` (model nhỏ, 22 dòng, ở nhánh `test/add-linear-model`) và `src/models/pgl_sum.py` (model từ repo công bố).

1. Sao chép `src/models/_template.py` thành `src/models/ten_model.py`, đổi tên lớp.
2. Giữ đúng giao diện: `__init__(self, input_dim, **params)` và
   `forward(self, visual_features, text_features=None)` với đầu vào `(B, T, D)`, đầu ra `(B, T)`
   trong [0, 1]; gắn decorator `@register_model("ten_model")`. `input_dim` do khung truyền vào từ dữ liệu,
   không đặt cứng 1024.
3. Thêm `from . import ten_model  # noqa: F401` vào cuối `src/models/__init__.py` (nhớ xuống dòng ở cuối file).
4. Tạo `configs/model/ten_model.yaml` với `name: ten_model` và các siêu tham số; tên khóa phải trùng tên
   tham số của `__init__`.
5. Chạy thử trên dữ liệu giả: `python main.py dataset=dummy model=ten_model train.epochs=2`, rồi chạy
   `python main.py dataset=tvsum model=ten_model` (cần có dữ liệu TVSum, xem mục 3). Nên viết thêm
   `tests/test_models_ten_model.py` kiểm tra hình dạng đầu ra, tham khảo `tests/test_models_pgl_sum.py`.
6. Kiểm tra không đụng luồng khác: `git diff --stat main` chỉ được liệt kê file trong `src/models/`,
   `configs/model/` và test.

Với repo công bố (VASNet, DR-DSN, SUM-GAN, PGL-SUM, ...):

- Chạy repo gốc ở thư mục ngoài repo nhóm trước, ghi F1 nguyên bản.
- Chép phần mô hình vào file mới; giữ URL nguồn, mã commit, giấy phép và thông báo bản quyền ở đầu file,
  và ghi vào `src/models/NOTES.md`. Bọc theo giao diện trên; nếu repo gốc có khởi tạo trọng số riêng thì đặt trong `__init__`.
- Siêu tham số huấn luyện của repo gốc đặt qua dòng lệnh (`train.lr=...`, `train.epochs=...`). Chỉ khi repo có loss,
  optimizer hoặc cách huấn luyện riêng (ví dụ học tăng cường) mới viết thêm trainer trong `src/training/` và chọn qua cấu hình.
- Ghi lại các khác biệt so với repo gốc (cách chọn epoch, chuẩn hóa nhãn, ...) trong `NOTES.md`.
- Nếu repo khó cài hoặc phụ thuộc thư viện quá cũ, đổi sang repo khác thay vì sửa môi trường quá một ngày.

## 8. Mở rộng sang VIDEO–TEXT

- Mẫu dữ liệu đã có sẵn khóa `text_features` (hiện là `None`) và `segment_metadata`.
- Model nhận tham số `text_features` nhưng bỏ qua; thêm nhánh TEXT chỉ cần điền
  `text_features` trong `src/data/dataset.py` và dùng nó trong model.
- `src/features/text_encoder.py` là chỗ để cài đặt bộ mã hóa văn bản (ví dụ RoBERTa).
- Không đặt cứng đầu vào model là `(T, 1024)`; luôn lấy `input_dim` từ dữ liệu.
- Tham số CLI `modality` đã có sẵn (`video`, `text`, `video_text`). Khi bổ sung nhánh TEXT, thêm
  `video_text` vào `SUPPORTED_MODALITIES` trong `src/experiment.py`; giá trị được ghi vào `metrics.json`.

## 9. Đã kiểm tra

- Dữ liệu giả: kiểm thử tự động, đổi tham số CLI, đổi model, `--multirun`, tạo video tóm tắt mở được.
- TVSum thật (đặc trưng GoogLeNet, 5-fold): `baseline`, `mlp`, `pgl_sum`; số liệu ở `docs/results.md`.
- Trên SumMe mới chạy model `baseline`, 1 seed.

Lưu ý: Hydra 1.3 lỗi trên Python 3.14, hãy dùng Python 3.10 – 3.12. Trên Windows, khi chuyển log ra file
(`| tee`), đặt `export PYTHONUTF8=1` để in được tiếng Việt.
