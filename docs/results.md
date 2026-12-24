# Kết quả thực nghiệm trên TVSum

Chạy ngày 23–24/12/2026 bằng `bash experiments/run_official.sh`, commit `5599c99`, CPU (laptop).
Đặc trưng GoogLeNet, 5-fold theo `datasets/tvsum/tvsum_splits.json`, ngân sách 15%.

## Bảng chính (5 fold)

| Model | Cấu hình | Seed | F1 (%) | Spearman | Kendall | Coverage (%) | Số tham số |
|---|---|---|---|---|---|---|---|
| mlp | hidden 256, lr 1e-4, 100 epoch | 1 | 61.45 | 0.4701 | 0.3286 | 14.8 | 262 657 |
| baseline (BiLSTM) | hidden 128, lr 1e-4, 100 epoch | 1 | 58.75 | 0.4352 | 0.3061 | 14.8 | 1 214 721 |
| pgl_sum | lr 5e-5, batch 40, 200 epoch | 1 | 58.45 | 0.4029 | 0.2844 | 14.9 | 9 443 329 |
| baseline (BiLSTM) | hidden 256, lr 1e-4, 100 epoch | 3 | 57.31 ± 0.53 | 0.3982 | 0.2799 | 14.8 | 2 757 121 |
| baseline (BiLSTM) | hidden 256, lr 5e-4, batch 4, 50 epoch | 1 | 55.59 | 0.3534 | 0.2449 | 14.8 | 2 757 121 |

Mốc tham chiếu (kiểm thử của thành viên B): điểm ngẫu nhiên F1 54.77; dùng thẳng `gtscore` F1 63.65.

## Multirun (chỉ fold 0, 30 epoch, minh họa chạy nhiều cấu hình)

| hidden | lr | F1 (%) | Spearman | Kendall |
|---|---|---|---|---|
| 128 | 1e-4 | 60.42 | 0.4009 | 0.2838 |
| 128 | 5e-4 | 58.04 | 0.4472 | 0.3078 |
| 128 | 1e-3 | 58.22 | 0.3816 | 0.2649 |
| 256 | 1e-4 | 62.17 | 0.4158 | 0.2938 |
| 256 | 5e-4 | 60.04 | 0.4234 | 0.2902 |
| 256 | 1e-3 | 55.43 | 0.3800 | 0.2627 |

Không so bảng này với bảng 5 fold.

## Giới hạn khi đọc số

- `mlp` và `pgl_sum` mới chạy 1 seed, chưa đủ để kết luận model nào tốt hơn. `±` là độ lệch giữa các seed.
- Spearman, Kendall tính với `gtscore` trung bình, không so trực tiếp với số tính theo từng người.
- `pgl_sum` trong khung khác repo gốc ở cách chọn epoch, chuẩn hóa nhãn và cộng dồn gradient.
- Không chọn cấu hình tốt nhất dựa trên fold kiểm tra: nhóm không có tập validation riêng.
- Thời gian train không so được giữa các dòng vì tốc độ máy thay đổi trong lúc chạy.
