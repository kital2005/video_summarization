# Mô hình và huấn luyện

Số liệu chính lấy từ `docs/results.md` (lần chạy chính thức, commit `289737d`).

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

**Siêu tham số chung** cho cả ba model: lr 1e-4, weight decay 0, batch size 8, 100 epoch. Model dùng chung cấu hình để chênh lệch kết quả chỉ đến từ
kiến trúc. Đây không phải cấu hình tốt nhất của từng model.

## 3. Kết quả

TVSum, 5-fold theo video (mục 2), trung bình 3 seed (42, 43, 44). "±" là độ lệch chuẩn của F1 giữa các seed.

| Model | F1 (%) | Spearman | Kendall | Coverage (%) | Số tham số | Thời gian train (s) |
|---|---|---|---|---|---|---|
| baseline (BiLSTM) | 55.72 ± 0.19 | 0.4101 | 0.2872 | 14.8 | 2.757.121 | 2.131 |
| mlp | 59.42 ± 0.04 | 0.4580 | 0.3191 | 14.8 | 262.657 | 134 |
| pgl_sum | 57.37 ± 0.20 | 0.4021 | 0.2811 | 14.9 | 9.443.329 | 5.369 |

Kết quả khi đổi tiền xử lý, learning rate và số chiều ẩn xem `docs/results.md`.
Mốc tham chiếu (kiểm thử của B): điểm ngẫu nhiên F1 54.77; dùng thẳng gtscore F1 63.65. Coverage của mọi model thấp hơn ngân sách 15%.

Spearman và Kendall tính với gtscore trung bình của người xem, không so trực tiếp với số tính theo từng người.
Thời gian train chỉ để tham khảo vì tốc độ máy thay đổi trong lúc chạy.

## 4. So sánh

**Giữa các model.**

- mlp cao nhất ở cả ba độ đo, F1 hơn baseline 3.70 điểm và hơn ở mọi fold, mọi seed.
- pgl_sum có F1 hơn baseline 1.65 điểm nhưng Spearman và Kendall thấp hơn một chút, nên chưa thể nói là tốt hơn.
- F1 của cả ba chỉ cao hơn mốc ngẫu nhiên (54.77) từ 1.0 đến 4.7 điểm và còn xa mốc gtscore (63.65), nên cần đọc kèm Spearman và Kendall.
- pgl_sum có số tham số gấp khoảng 36 lần mlp và train lâu gấp khoảng 40 lần, nhưng không cho kết quả tốt hơn trong thiết lập này.
  Giả thuyết (chưa kiểm chứng): với 40 video huấn luyện mỗi fold, mô hình lớn khó có lợi thế. Kết quả không kết luận PGL-SUM kém hơn nói chung.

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
| Seed | 12345 | 42, 43, 44 |
| Đánh giá | Mỗi epoch, bằng script riêng | Sau khi huấn luyện xong, trong khung |

Hạn chế:

- So sánh mô hình chỉ làm trên TVSum; mỗi fold chỉ có 10 video kiểm tra nên kết quả dao động; kết quả SumMe mới có 1 seed.
- Các giá trị được so trên fold kiểm tra, không có validation riêng, nên không dùng để công bố cấu hình tốt nhất.
- F1 chỉ cách mốc ngẫu nhiên vài điểm; Spearman và Kendall tính với gtscore trung bình.
- Chạy trên CPU; thời gian huấn luyện không so sánh được với GPU của tác giả.
- Cấu hình YAML minh họa trong đề của cô (lr 0.0001, 100 epoch, hidden_dim 256...) chỉ là ví dụ, không phải siêu tham số tối ưu.

## 6. Tái lập

Từ thư mục gốc của repo:

```
SEEDS="42 43 44" bash experiments/run_official.sh
```

Toàn bộ mất khoảng 19 giờ trên CPU laptop. Kết quả nằm trong `outputs/official_v3`, commit đã dùng ghi trong `commit.txt`. Thư mục `outputs/` không đưa lên git.

Dòng "Khung, split 0" ở mục 4 chạy bằng nhóm `pgl_goc` của script trên. Dòng "3 seed" chạy bằng lệnh:

```
python main.py --multirun dataset=tvsum dataset.split_file=datasets/tvsum/tvsum_splits.json model=pgl_sum seed=42,43,44 train.lr=5e-5 train.weight_decay=1e-5 train.epochs=200 train.batch_size=40 output.save_videos=false
```
