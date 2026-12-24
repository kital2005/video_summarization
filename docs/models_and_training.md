# Mô hình và huấn luyện

> Chủ sở hữu: thành viên C. Các chỗ `[ĐIỀN: ...]` cần thay bằng số liệu thật trước khi nộp.

## 1. Mô hình baseline: PGL-SUM

PGL-SUM (Apostolidis, Balaouras, Mezaris, Patras, "Combining Global and Local Attention with Positional
Encoding for Video Summarization", IEEE ISM 2021) là mô hình tóm tắt video có giám sát: nhận đặc trưng thị giác
của từng đoạn video (GoogLeNet pool5, 1024 chiều) và dự đoán độ quan trọng của từng đoạn trong khoảng [0, 1].

Kiến trúc (theo mã nguồn của tác giả):

1. **Attention toàn cục**: 8 đầu, tính quan hệ giữa mọi cặp đoạn trong video, cộng mã hóa vị trí tuyệt đối (hàm sin/cos).
2. **Attention cục bộ**: video được chia thành 4 đoạn liên tiếp, mỗi đoạn có attention riêng (4 đầu); kết quả
   được chuẩn hóa L2 rồi hợp nhất với đầu ra toàn cục bằng phép cộng (fusion "add").
3. **Phần hồi quy**: cộng residual, dropout 0.5, LayerNorm, rồi hai lớp tuyến tính (1024 → 1024 → 1) với ReLU,
   dropout, LayerNorm và sigmoid để ra điểm quan trọng.

Mô hình có 9.443.329 tham số trong khung (README của tác giả ghi 9.44 triệu).

**Nguồn và giấy phép.** Mã lấy từ https://github.com/e-apostolidis/PGL-SUM, commit `81d0d6d`. Giấy phép chỉ cho học thuật,
phi thương mại; thông báo bản quyền được giữ ở đầu file `src/models/pgl_sum.py`.

**Cách đưa vào khung.** Phần mô hình giữ nguyên; chỉ thêm lớp bọc `PGLSum` (đăng ký `@register_model("pgl_sum")`)
nhận đầu vào `(B, T, D)` và trả `(B, T)`, `input_dim` lấy từ dữ liệu, khởi tạo trọng số xavier đặt trong `__init__`.
Hai thay đổi nhỏ khác: gộp các import vào một file, và bỏ qua đoạn rỗng khi video quá ngắn. Xem `src/models/NOTES.md`.

**Hai model so sánh có sẵn trong khung** (cùng giao diện, đăng ký trong `src/models/baseline.py`):

- `mlp`: hai lớp tuyến tính (D → 256 → 1) với ReLU và dropout 0.2, chấm điểm từng đoạn độc lập, không dùng thông tin
  các đoạn lân cận (262.657 tham số khi D = 1024).
- `baseline`: BiLSTM một lớp (hidden 256) cộng lớp đầu ra hai tầng; xử lý chuỗi đoạn theo thứ tự thời gian
  (2.757.121 tham số khi D = 1024).

Trong báo cáo, "baseline" gồm hai lớp: mô hình đã công bố (PGL-SUM) và hai mô hình nhẹ của khung (`baseline` BiLSTM, `mlp`)
dùng làm mốc so sánh.

## 2. Cấu hình huấn luyện

Cả ba model dùng **cùng** cấu hình để so sánh công bằng (lấy theo repo gốc của PGL-SUM):

| Tham số | Giá trị |
|---|---|
| Dữ liệu | TVSum (50 video), đặc trưng GoogLeNet pool5 1024 chiều |
| Giao thức | 5-fold theo video; file split chung `datasets/tvsum/tvsum_splits.json` (giống split của repo gốc) |
| Optimizer | Adam |
| Learning rate | 5e-5 |
| Weight decay | 1e-5 |
| Số epoch | 200 |
| Batch size | 40 video mỗi lần cập nhật (cộng dồn gradient) |
| Loss | MSE giữa điểm dự đoán và điểm gtscore (kéo giãn min-max từng video) |
| Gradient clip | 5.0 |
| Khởi tạo | pgl_sum: xavier (gain căn 2), bias 0.1; mlp, baseline: mặc định PyTorch |
| Seed | 42, 43, 44 |
| Ngân sách tóm tắt | 15% độ dài video (chọn đoạn bằng knapsack) |
| Epoch dùng để đánh giá | Epoch cuối (không chọn epoch) |
| Thiết bị | CPU |

## 3. Kết quả

TVSum, 5-fold theo video, 3 seed (42, 43, 44), cùng file split, cùng cấu hình huấn luyện (mục 2). F1, Spearman, Kendall
là trung bình 5 fold rồi trung bình 3 seed; "±" là độ lệch chuẩn của F1 giữa các seed.

| Model | F1 (%) | Spearman | Kendall | Coverage (%) | Số tham số | Thời gian huấn luyện (s mỗi run) |
|---|---|---|---|---|---|---|
| baseline (BiLSTM) | 61.66 ± 0.77 | 0.4800 | 0.3385 | 14.8 | 2.757.121 | 2187.7 |
| mlp | 60.32 ± 0.18 | 0.3789 | 0.2600 | 14.8 | 262.657 | 96.8 |
| pgl_sum | 58.15 ± 0.46 | 0.4030 | 0.2832 | 14.9 | 9.443.329 | 4198.7 |

Ngân sách tóm tắt là 15%; coverage của cả ba model đều thấp hơn 15%.

Thời gian huấn luyện là trung bình mỗi run (gồm 5 fold) trên CPU laptop; không so sánh được với GPU của tác giả.

Spearman và Kendall được tính theo định nghĩa của nhóm: [ĐIỀN: chép 1 đến 2 câu từ `docs/data_and_evaluation.md`
(tính với điểm trung bình hay với từng người xem)].

## 4. So sánh

**Giữa các model (cùng split, cùng seed, cùng cấu hình).**

- Về F1: baseline (61.66) cao hơn mlp (60.32), và mlp cao hơn pgl_sum (58.15). Về Spearman và Kendall: baseline cao nhất,
  tiếp theo là pgl_sum, cuối cùng là mlp.
- Khoảng cách giữa pgl_sum và hai model còn lại (2.2 và 3.5 điểm F1) lớn hơn nhiều so với độ lệch giữa các seed (0.18 đến 0.77),
  nên trong cấu hình này pgl_sum thấp hơn ổn định. Khoảng cách baseline và mlp (1.3 điểm) gần bằng độ lệch seed của baseline (0.77),
  nên kết luận về hai model này kém chắc hơn.
- Độ lệch chuẩn chỉ phản ánh dao động theo seed; cả ba seed dùng chung một cách chia 5 fold và mỗi fold chỉ có 10 video kiểm tra,
  nên kết quả chưa nói được mức dao động khi đổi cách chia dữ liệu.
- pgl_sum có số tham số gấp khoảng 36 lần mlp và 3.4 lần baseline, thời gian huấn luyện lâu nhất. Giả thuyết (chưa kiểm chứng):
  với khoảng 40 video huấn luyện mỗi fold, mô hình lớn khó cho lợi thế rõ rệt, và khung dùng epoch cuối thay vì chọn epoch.
  Kết quả này chỉ nói về thiết lập thực nghiệm của nhóm, không kết luận PGL-SUM kém hơn nói chung.

**Với repo gốc.**

| | F1 (%) |
|---|---|
| Repo gốc, TVSum split 0, epoch chọn theo loss huấn luyện | 59.86 |
| Repo gốc, TVSum split 0, epoch cuối | [ĐIỀN: số từ f_scores.txt] |
| Khung, pgl_sum, split 0, seed 42, epoch cuối | 56.49 |
| Khung, pgl_sum, trung bình 5 fold, 3 seed | 58.15 ± 0.46 |
| Số công bố của PGL-SUM cho TVSum (bài báo, theo trang tổng hợp kết quả) | 61.0 |

Khung thấp hơn repo gốc 3.37 điểm ở split 0 và thấp hơn số công bố khoảng 2.9 điểm khi lấy trung bình. Nguyên nhân có thể
gồm: khung dùng epoch cuối còn repo gốc chọn epoch theo loss huấn luyện; seed khác (42 so với 12345); cách cộng dồn
gradient và chuẩn hóa nhãn khác (mục 5). Số 61.0 cần đối chiếu với bài báo để biết thuộc chế độ chọn epoch nào.
Lưu ý: F1 của baseline BiLSTM trong khung (61.66) cao hơn số công bố của PGL-SUM, nhưng hai con số không so trực tiếp được
(khác cách chọn epoch, khác seed, mỗi fold chỉ 10 video kiểm tra).

Spearman và Kendall của khung chưa so trực tiếp với 0.206 và 0.157 trong README của tác giả,
vì chưa xác nhận hai bên tính cùng một cách.

## 5. Khác biệt so với repo gốc và hạn chế

| Mục | Repo gốc | Khung |
|---|---|---|
| Cộng dồn gradient | Cộng tổng gradient của các video rồi clip | Chia loss cho batch size (trung bình) rồi clip |
| Nhãn | gtscore nguyên bản (lớn nhất khoảng 0.5 đến 0.7 ở các video đã kiểm tra) | Kéo giãn min-max từng video về [0, 1] |
| Chọn epoch | Theo loss huấn luyện | Epoch cuối |
| Seed | 12345 | 42, 43, 44 |
| Đánh giá | Mỗi epoch, bằng script riêng | Sau khi huấn luyện xong, trong khung |

Hạn chế:

- Chỉ dùng một bộ dữ liệu (TVSum), 3 seed; mỗi fold chỉ có 10 video kiểm tra nên kết quả dao động.
- Chạy trên CPU; thời gian huấn luyện không so sánh được với GPU của tác giả.
- Cả ba model dùng chung siêu tham số của repo gốc PGL-SUM, không tối ưu riêng cho `mlp` và `baseline`.
- Cấu hình YAML minh họa trong đề của cô (lr 0.0001, 100 epoch, hidden_dim 256...) chỉ là ví dụ, không phải
  siêu tham số tối ưu; nhóm không dùng chúng làm cấu hình chính thức.

## 6. Tái lập

Môi trường: Windows, Python 3.10.11, PyTorch 2.14.1 (CPU). Commit đã chạy: `[ĐIỀN: git rev-parse --short HEAD]`.

```
python main.py --multirun dataset=tvsum model=pgl_sum seed=42,43,44 train.lr=5e-5 train.weight_decay=1e-5 train.epochs=200 train.batch_size=40 output.save_videos=false
python main.py --multirun dataset=tvsum model=mlp seed=42,43,44 train.lr=5e-5 train.weight_decay=1e-5 train.epochs=200 train.batch_size=40 output.save_videos=false
python main.py --multirun dataset=tvsum model=baseline seed=42,43,44 train.lr=5e-5 train.weight_decay=1e-5 train.epochs=200 train.batch_size=40 output.save_videos=false
python scripts/aggregate_results.py
```

Kết quả nằm trong `outputs/tvsum/<model>/run_xxx/` (config.yaml, metrics.json, log.txt, predictions.npz) và bảng tổng hợp
`outputs/summary.md`, `outputs/summary.csv`. Thư mục `outputs/` không đưa lên git (để trên ổ chung).
