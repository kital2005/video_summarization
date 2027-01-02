# Kết quả thực nghiệm

Chạy ngày 1/1 và 2/1/2027 trên một laptop, CPU, commit `289737d`:

```bash
SEEDS="42 43 44" bash experiments/run_official.sh
```

Đặc trưng GoogLeNet, 5 fold theo video (`splits_5fold_seed42.json`), ngân sách 15%. Trong mỗi bảng chỉ một giá trị thay đổi, các giá trị
còn lại giữ như sau: batch size 8, lr 1e-4, 100 epoch, weight decay 0, hidden 256, không tiền xử lý, không early stopping.

Mỗi dòng là trung bình 3 seed (42, 43, 44), `±` là độ lệch chuẩn của F1 giữa các seed. Cột "Hơn mốc" là số lần F1 của một fold cao hơn dòng mốc
cùng seed, trên tổng 15 lần (5 fold x 3 seed).

## Mô hình (TVSum)

| Mô hình | F1 (%) | Spearman | Kendall | Coverage (%) | Hơn mốc | Số trọng số | Huấn luyện (s) |
|---|---|---|---|---|---|---|---|
| BiLSTM (`baseline`, mốc) | 55.72 ± 0.19 | 0.4101 | 0.2872 | 14.8 | - | 2 757 121 | 2 131 |
| MLP (`mlp`) | 59.42 ± 0.04 | 0.4580 | 0.3191 | 14.8 | 15/15 | 262 657 | 134 |
| PGL-SUM (`pgl_sum`) | 57.37 ± 0.20 | 0.4021 | 0.2811 | 14.9 | 9/15 | 9 443 329 | 5 369 |

Mốc tham chiếu: điểm ngẫu nhiên F1 54.77; dùng thẳng `gtscore` F1 63.65.

## Tiền xử lý (TVSum, BiLSTM)

| `preprocess` | F1 (%) | Spearman | Kendall | Hơn mốc |
|---|---|---|---|---|
| `none` (mốc) | 55.72 ± 0.19 | 0.4101 | 0.2872 | - |
| `subsample` | 54.34 ± 0.41 | 0.3989 | 0.2783 | 3/15 |
| `smooth` | 55.97 ± 0.59 | 0.4124 | 0.2888 | 10/15 |
| `zscore` | 56.07 ± 0.41 | 0.4214 | 0.2953 | 9/15 |
| `minmax` | 52.21 ± 0.10 | 0.3550 | 0.2456 | 1/15 |

## Learning rate (TVSum, BiLSTM)

| `train.lr` | F1 (%) | Spearman | Kendall | Hơn mốc |
|---|---|---|---|---|
| 5e-5 | 56.71 ± 0.41 | 0.4484 | 0.3165 | 10/15 |
| 1e-4 (mốc) | 55.72 ± 0.19 | 0.4101 | 0.2872 | - |
| 5e-4 | 51.79 ± 0.48 | 0.3482 | 0.2408 | 0/15 |

## Số chiều ẩn (TVSum, BiLSTM)

| `model.hidden_dim` | F1 (%) | Spearman | Kendall | Hơn mốc | Số trọng số |
|---|---|---|---|---|---|
| 128 | 55.89 ± 0.53 | 0.4194 | 0.2949 | 9/15 | 1 214 721 |
| 256 (mốc) | 55.72 ± 0.19 | 0.4101 | 0.2872 | - | 2 757 121 |

## SumMe

BiLSTM, seed 42. `±` là độ lệch giữa các fold.

| F1 (%) | Spearman | Kendall | Coverage (%) |
|---|---|---|---|
| 42.17 ± 6.00 | -0.0973 | -0.0674 | 14.6 |

Xuất được 3 video tóm tắt có tiếng: `Air_Force_One`, `Eiffel Tower`, `Cockpit_Landing`.

## Nhận xét

- MLP cao nhất ở cả ba độ đo và hơn baseline ở mọi fold, mọi seed.
- PGL-SUM có F1 cao hơn baseline nhưng Spearman và Kendall thấp hơn một chút, nên chưa thể nói là tốt hơn.
- `minmax`, `subsample` và lr 5e-4 làm kết quả giảm.
- `smooth`, `zscore` và hidden 128 chỉ chênh mốc dưới 0.4 điểm F1, chưa thấy khác biệt rõ.
- lr 5e-5 cao hơn mốc khoảng 1 điểm F1, Spearman cao hơn ở cả 3 seed.

## Giới hạn khi đọc số

- F1 của các mô hình chỉ hơn mốc ngẫu nhiên vài điểm, cần đọc cùng Spearman và Kendall.
- Các giá trị được so trên tập kiểm tra, không dùng validation riêng, nên bảng cho thấy ảnh hưởng của từng giá trị chứ không dùng để công bố
  cấu hình tốt nhất.
- Ba mô hình dùng chung một cấu hình, không phải cấu hình tốt nhất của từng mô hình.
- Spearman, Kendall tính với `gtscore` trung bình, không so trực tiếp với số tính theo từng người.
- Thời gian huấn luyện chỉ để tham khảo vì tốc độ máy thay đổi trong lúc chạy.
