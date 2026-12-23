# Dữ liệu và đánh giá (thành viên B)

## 1. Dữ liệu

- Bộ TVSum: 50 video YouTube, mỗi video có 20 người chấm điểm.
- Đặc trưng: `eccv16_dataset_tvsum_google_pool5.h5` (GoogLeNet pool5, 1024 chiều, khoảng 2 khung/giây), lấy từ repo PGL-SUM.
- Chia 5 fold: `datasets/tvsum/tvsum_splits.json` của PGL-SUM, dùng chung cho mọi model.
- Video gốc: `tvsum50_ver_1_1.tgz`. File h5 không có tên video, nên `src/data/map_videos.py` ghép theo số khung hình (sai lệch tối đa 2 khung). Ghép duy nhất được 50/50 video, bảng ánh xạ ở `datasets/tvsum/video_map.json`.
- File h5 và video không đưa lên git.

## 2. Cách tạo bản tóm tắt

1. Model cho điểm từng khung được lấy mẫu (`picks`).
2. Gán điểm đó cho các khung của video gốc.
3. Điểm mỗi đoạn (`change_points`) là trung bình điểm các khung trong đoạn.
4. Knapsack 0/1 chọn các đoạn có tổng điểm lớn nhất, dài không quá 15% video.

## 3. Độ đo

**F1-score.** So bản tóm tắt máy với bản tóm tắt của từng người theo khung hình: P = phần trùng / độ dài bản máy, R = phần trùng / độ dài bản người, F1 = 2PR / (P + R). Với TVSum lấy trung bình trên 20 người.

**Spearman.** Đổi điểm dự đoán và điểm `gtscore` thành thứ hạng, rồi tính tương quan Pearson giữa hai dãy hạng.

**Kendall.** Xét mọi cặp khung: cặp được xếp cùng thứ tự ở hai dãy là thuận, ngược lại là nghịch. Hệ số là (số cặp thuận − số cặp nghịch) / tổng số cặp, có hiệu chỉnh khi điểm bằng nhau (tau-b).

Cả hai nằm trong khoảng −1 đến 1, gần 0 nghĩa là gần như không liên quan.

**Giới hạn:** Spearman và Kendall ở đây so với `gtscore` (điểm trung bình), không tính riêng theo từng người, nên không so trực tiếp được với các bài báo dùng cách theo từng người.

## 4. Kiểm tra cách chấm

`tests/test_data_eval_real.py`, trên 50 video:

| Điểm đưa vào | F1 (%) |
|---|---|
| `gtscore` | 63.65 |
| Ngẫu nhiên (seed 42) | 54.77 |

Điểm ngẫu nhiên vẫn đạt F1 khá cao vì việc chia đoạn và knapsack ảnh hưởng mạnh đến kết quả. Vì vậy cần xem thêm Spearman và Kendall.

## 5. Kết quả baseline (5 fold, 100 epoch, seed 42)

| F1 (%) | Spearman | Kendall | Thời gian train (s) | Số tham số |
|---|---|---|---|---|
| 58.16 ± 1.45 | 0.4142 | 0.2926 | 792.5 | 2 757 121 |

Lệnh chạy: `python main.py dataset=tvsum` (CPU).
