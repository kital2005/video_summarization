# Kết quả thực nghiệm trên TVSum

Chạy ngày 24/12/2026 bằng `ROOT=outputs/official_v2 bash experiments/run_official.sh`, commit `a838f13`, CPU (laptop),
mất khoảng 6 giờ 30 phút. Đặc trưng GoogLeNet, 5-fold theo video, các fold không trùng video kiểm tra
(`split_seed=42`, file `datasets/tvsum/splits_5fold_seed42.json`), ngân sách 15%.

## Bảng chính (5 fold)

| Model | Cấu hình | Số seed | F1 (%) | Spearman | Kendall | Coverage (%) | Số tham số | Thời gian train (s) |
|---|---|---|---|---|---|---|---|---|
| mlp | hidden 256, lr 1e-4, batch 8, 100 epoch | 1 | 59.41 | 0.4582 | 0.3193 | 14.8 | 262 657 | 201 |
| pgl_sum | lr 5e-5, batch 40, 200 epoch | 1 | 56.39 | 0.3927 | 0.2724 | 14.9 | 9 443 329 | 12 104 |
| baseline (BiLSTM) | hidden 128, lr 1e-4, batch 8, 100 epoch | 1 | 56.33 | 0.4157 | 0.2933 | 14.8 | 1 214 721 | 1 354 |
| baseline (BiLSTM) | hidden 256, lr 1e-4, batch 8, 100 epoch | 3 | 55.72 ± 0.19 | 0.4101 | 0.2872 | 14.8 | 2 757 121 | 2 558 |
| baseline (BiLSTM) | hidden 256, lr 5e-4, batch 4, 50 epoch | 1 | 52.65 | 0.3586 | 0.2485 | 14.8 | 2 757 121 | 1 495 |

Mốc tham chiếu (kiểm thử của thành viên B): điểm ngẫu nhiên F1 54.77; dùng thẳng `gtscore` F1 63.65.

## Multirun (chỉ fold 0, 30 epoch, minh họa chạy nhiều cấu hình)

| hidden | lr | F1 (%) | Spearman | Kendall |
|---|---|---|---|---|
| 128 | 1e-4 | 56.87 | 0.4048 | 0.2841 |
| 128 | 5e-4 | 56.64 | 0.5046 | 0.3512 |
| 128 | 1e-3 | 56.11 | 0.4576 | 0.3175 |
| 256 | 1e-4 | 58.67 | 0.4565 | 0.3177 |
| 256 | 5e-4 | 55.74 | 0.4799 | 0.3320 |
| 256 | 1e-3 | 54.22 | 0.4537 | 0.3158 |

Không so bảng này với bảng 5 fold.

## Giới hạn khi đọc số

- F1 của các model chỉ cách mốc ngẫu nhiên vài điểm (có cấu hình thấp hơn), nên cần xem thêm Spearman và Kendall.
- `mlp` và `pgl_sum` mới chạy 1 seed, chưa đủ để kết luận model nào tốt hơn. `±` là độ lệch giữa các seed.
- Spearman, Kendall tính với `gtscore` trung bình, không so trực tiếp với số tính theo từng người.
- `pgl_sum` trong khung khác repo gốc ở cách chọn epoch, chuẩn hóa nhãn và cộng dồn gradient.
- Không chọn cấu hình tốt nhất dựa trên fold kiểm tra: nhóm không có tập validation riêng.
- Thời gian train chỉ để tham khảo vì tốc độ máy thay đổi trong lúc chạy.
