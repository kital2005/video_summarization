# Mô hình và huấn luyện

Số liệu chính lấy từ `docs/results.md` (lần chạy chính thức, commit `a838f13`).

## 1. Các mô hình

Baseline của nhóm là **BiLSTM** (`model=baseline`). `mlp` và `pgl_sum` là hai mô hình dùng để so sánh với baseline.

| Model | File | Lớp |
|---|---|---|
| `baseline` | `src/models/baseline.py` | `BiLSTMScorer` |
| `mlp` | `src/models/mlp.py` | `MLPScorer` |
| `pgl_sum` | `src/models/pgl_sum.py` | `PGLSumScorer` |

### PGL-SUM

PGL-SUM (Apostolidis, Balaouras, Mezaris, Patras, "Combining Global and Local Attention with Positional
Encoding for Video Summarization", IEEE ISM 2021) là mô hình tóm tắt video có giám sát: nhận đặc trưng thị giác
của từng đoạn video (GoogLeNet pool5, 1024 chiều) và dự đoán độ quan trọng của từng đoạn trong khoảng [0, 1].

Kiến trúc (theo mã nguồn của tác giả):

1. **Attention toàn cục**: 8 đầu, tính quan hệ giữa mọi cặp đoạn trong video, cộng mã hóa vị trí tuyệt đối (hàm sin/cos).
2. **Attention cục bộ**: video được chia thành 4 đoạn liên tiếp, mỗi đoạn có attention riêng (4 đầu); kết quả
   được chuẩn hóa L2 rồi hợp nhất với đầu ra toàn cục bằng phép cộng (`model.attn_fusion=add`).
3. **Phần hồi quy**: cộng residual, dropout 0.5, LayerNorm, rồi hai lớp tuyến tính (1024 → 1024 → 1) với ReLU,
   dropout, LayerNorm và sigmoid để ra điểm quan trọng.

Mô hình có 9.443.329 tham số trong khung (README của tác giả ghi 9.44 triệu).

**Nguồn và giấy phép.** Mã lấy từ https://github.com/e-apostolidis/PGL-SUM, commit `81d0d6d`. Giấy phép chỉ cho học thuật,
phi thương mại; thông báo bản quyền được giữ ở đầu file `src/models/pgl_sum.py`.

**Cách đưa vào khung.** Phần mô hình giữ nguyên; chỉ thêm lớp bọc `PGLSumScorer` (đăng ký `@register_model("pgl_sum")`)
nhận đầu vào `(B, T, D)` và trả `(B, T)`, `input_dim` lấy từ dữ liệu, khởi tạo trọng số xavier đặt trong `__init__`.
Hai thay đổi nhỏ khác: gộp các import vào một file, và bỏ qua đoạn rỗng khi video quá ngắn. Xem `src/models/NOTES.md`.

### BiLSTM và MLP

- `mlp`: hai lớp tuyến tính (D → 256 → 1) với ReLU và dropout 0.2, chấm điểm từng đoạn độc lập, không dùng thông tin
  các đoạn lân cận (262.657 tham số khi D = 1024).
- `baseline`: BiLSTM một lớp (hidden 256) cộng lớp đầu ra hai tầng; xử lý chuỗi đoạn theo thứ tự thời gian
  (2.757.121 tham số khi D = 1024).

## 2. Cấu hình huấn luyện

**Giao thức chung** (cả ba model): TVSum 50 video, đặc trưng GoogLeNet pool5 1024 chiều; 5-fold theo video, các fold không trùng
video kiểm tra (`split_seed=42`, file `datasets/tvsum/splits_5fold_seed42.json`); ngân sách tóm tắt 15% (chọn đoạn bằng knapsack);
Adam, loss MSE với gtscore kéo giãn min-max từng video, gradient clip 5.0; đánh giá ở epoch cuối; chạy trên CPU.

**Siêu tham số từng model** (lấy từ bảng chính trong `docs/results.md`):

| Model | Learning rate | Weight decay | Batch size | Epoch | Ghi chú |
|---|---|---|---|---|---|
| pgl_sum | 5e-5 | 1e-5 | 40 | 200 | Theo cấu hình của repo gốc; khởi tạo xavier, dropout 0.5 |
| mlp | 1e-4 | 0 | 8 | 100 | Mặc định của khung; hidden 256, dropout 0.2 |
| baseline (BiLSTM) | 1e-4 | 0 | 8 | 100 | Mặc định của khung; hidden 256 (3 seed) và hidden 128 (1 seed) |

pgl_sum dùng cấu hình của repo gốc còn mlp và baseline dùng mặc định của khung, nên chênh lệch kết quả gồm cả ảnh hưởng của
cấu hình, không chỉ của kiến trúc.

## 3. Kết quả

TVSum, 5-fold theo video (mục 2). F1, Spearman, Kendall là trung bình 5 fold; với nhiều seed thì lấy trung bình các seed,
"±" là độ lệch chuẩn của F1 giữa các seed.

| Model | Số seed | F1 (%) | Spearman | Kendall | Coverage (%) | Số tham số | Thời gian train (s) |
|---|---|---|---|---|---|---|---|
| mlp | 1 | 59.41 | 0.4582 | 0.3193 | 14.8 | 262.657 | 201 |
| pgl_sum | 1 | 56.39 | 0.3927 | 0.2724 | 14.9 | 9.443.329 | 12.104 |
| baseline (BiLSTM, hidden 256) | 3 | 55.72 ± 0.19 | 0.4101 | 0.2872 | 14.8 | 2.757.121 | 2.558 |

Các cấu hình baseline khác (hidden 128; lr 5e-4, batch 4, 50 epoch) và bảng multirun xem `docs/results.md`.
Mốc tham chiếu (kiểm thử của B): điểm ngẫu nhiên F1 54.77; dùng thẳng gtscore F1 63.65. Coverage của mọi model thấp hơn ngân sách 15%.

Spearman và Kendall tính với gtscore trung bình của người xem, không so trực tiếp với số tính theo từng người.
Thời gian train chỉ để tham khảo vì tốc độ máy thay đổi trong lúc chạy.

## 4. So sánh

**Giữa các model.**

- F1: mlp (59.41) cao hơn pgl_sum (56.39) khoảng 3 điểm, pgl_sum cao hơn baseline (55.72 ± 0.19) khoảng 0.7 điểm. Về Spearman và Kendall,
  thứ tự là mlp, baseline, pgl_sum.
- mlp và pgl_sum mới chạy 1 seed nên chưa đủ để kết luận model nào tốt hơn.
- F1 của cả ba chỉ cao hơn mốc ngẫu nhiên (54.77) từ 1.0 đến 4.6 điểm và còn xa mốc gtscore (63.65), nên cần đọc kèm Spearman và Kendall.
- pgl_sum có số tham số gấp khoảng 36 lần mlp và thời gian train gấp khoảng 60 lần, nhưng không cho kết quả tốt hơn trong thiết lập này.
  Giả thuyết (chưa kiểm chứng): với khoảng 40 video huấn luyện mỗi fold, mô hình lớn khó có lợi thế; ngoài ra cấu hình huấn luyện của các model khác nhau (mục 2).
  Kết quả chỉ nói về thiết lập của nhóm, không kết luận PGL-SUM kém hơn nói chung.

**Đối chiếu với repo gốc** (chỉ pgl_sum, dùng 5 split của repo gốc `tvsum_splits.json`, không phải kết quả chính):

| | F1 (%) |
|---|---|
| Repo gốc, split 0, epoch chọn theo loss huấn luyện | 59.86 |
| Khung, split 0, seed 42, epoch cuối | 56.49 |
| Khung, trung bình 5 split gốc, 3 seed (42, 43, 44) | 58.15 ± 0.46 |
| Số công bố của PGL-SUM trên TVSum (bài báo, theo trang tổng hợp kết quả) | 61.0 |

Khung thấp hơn repo gốc 3.37 điểm ở split 0 và thấp hơn số công bố khoảng 2.9 điểm. Nguyên nhân có thể: khung dùng epoch cuối còn repo gốc
chọn epoch theo loss huấn luyện; seed khác (42 so với 12345); cách cộng dồn gradient và chuẩn hóa nhãn khác (mục 5). Số 61.0 cần đối chiếu
với bài báo để biết thuộc chế độ chọn epoch nào. Bảng này không so với bảng chính vì hai bên dùng cách chia fold khác nhau.

## 5. Khác biệt so với repo gốc và hạn chế

| Mục | Repo gốc | Khung |
|---|---|---|
| Cộng dồn gradient | Cộng tổng gradient của các video rồi clip | Chia loss cho batch size (trung bình) rồi clip |
| Nhãn | gtscore nguyên bản (lớn nhất khoảng 0.5 đến 0.7 ở các video đã kiểm tra) | Kéo giãn min-max từng video về [0, 1] |
| Chọn epoch | Theo loss huấn luyện | Epoch cuối |
| Seed | 12345 | 42 (và 43, 44 cho một số cấu hình) |
| Đánh giá | Mỗi epoch, bằng script riêng | Sau khi huấn luyện xong, trong khung |

Hạn chế:

- Chỉ một bộ dữ liệu (TVSum); mỗi fold chỉ có 10 video kiểm tra nên kết quả dao động; mlp và pgl_sum mới có 1 seed.
- Các model dùng cấu hình huấn luyện khác nhau (mục 2); nhóm không có tập validation riêng nên không chọn cấu hình tốt nhất theo fold kiểm tra.
- F1 chỉ cách mốc ngẫu nhiên vài điểm; Spearman và Kendall tính với gtscore trung bình.
- Chạy trên CPU; thời gian huấn luyện không so sánh được với GPU của tác giả.
- Cấu hình YAML minh họa trong đề của cô (lr 0.0001, 100 epoch, hidden_dim 256...) chỉ là ví dụ, không phải siêu tham số tối ưu.

## 6. Tái lập

Lần chạy chính thức (commit `a838f13`, CPU laptop, khoảng 6 giờ 30 phút), từ thư mục gốc của repo:

```
ROOT=outputs/official_v2 bash experiments/run_official.sh
```

Script mặc định chạy pgl_sum với một seed (`PGL_SEEDS="42"`, `PGL_EP=200`); muốn 3 seed thì đặt `PGL_SEEDS="42 43 44"`.
Commit và ngày chạy được ghi trong `outputs/official_v2/official_run_info.txt`. Thư viện theo `requirements.txt`. Mỗi run lưu `config.yaml`, `metrics.json`, `log.txt`, `predictions.npz` (cách đặt tên thư mục run: xem README);
bảng tổng hợp bằng `python scripts/aggregate_results.py`. Thư mục `outputs/` không đưa lên git, để trên ổ chung.

Phép đối chiếu với repo gốc (mục 4) dùng lệnh:

```
python main.py --multirun dataset=tvsum dataset.split_file=datasets/tvsum/tvsum_splits.json model=pgl_sum seed=42,43,44 train.lr=5e-5 train.weight_decay=1e-5 train.epochs=200 train.batch_size=40 output.save_videos=false
```
