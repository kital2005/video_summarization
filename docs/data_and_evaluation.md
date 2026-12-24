# Dữ liệu và đánh giá (thành viên B)

## 1. Dữ liệu

- TVSum: 50 video YouTube thuộc 10 thể loại (5 video mỗi loại), mỗi video có 20 người chấm điểm quan trọng (thang 1–5) cho từng đoạn 2 giây.
- SumMe: 25 video, mỗi video có ít nhất 15 người tự tạo bản tóm tắt.
- Trong file h5 TVSum: 2 500–19 406 khung mỗi video, 167–1 294 khung được lấy mẫu (mỗi 15 khung), 17–130 đoạn.
- Mỗi video gồm: `features`, `picks`, `change_points` (phân đoạn), `gtscore` (nhãn trung bình), `user_summary` (tóm tắt tham chiếu của 20 người).
- Đặc trưng: `eccv16_dataset_tvsum_google_pool5.h5` (GoogLeNet pool5, 1024 chiều, khoảng 2 khung/giây), lấy từ repo PGL-SUM.
- Chia 5-fold theo video, seed 42 (`datasets/tvsum/splits_5fold_seed42.json`): mỗi video được kiểm tra đúng một lần, mọi model dùng chung.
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

## 5. Kết quả baseline (5-fold, seed 42)

| F1 (%) | Spearman | Kendall | Coverage (%) | Thời gian train (s) | Số tham số |
|---|---|---|---|---|---|
| 55.50 ± 3.33 | 0.4083 | 0.2867 | 14.8 | 744.2 | 2 757 121 |

hidden 256, 100 epoch, CPU. Lệnh: `python main.py dataset=tvsum output.max_videos_per_fold=3`. `±` là độ lệch giữa các fold. Bảng so sánh các model: `docs/results.md`.

## 6. Video tóm tắt

Mỗi fold tạo 3 video trong `summary_videos/` của lần chạy trên. Ngân sách 15%, coverage trung bình 14.8%. Âm thanh của đúng các đoạn được chọn được ghép vào bằng ffmpeg (`imageio-ffmpeg`); video gốc không có tiếng thì bản tóm tắt cũng không có.

## 7. SumMe

- 25 video; file `eccv16_dataset_summe_google_pool5.h5` (repo PGL-SUM) có sẵn `video_name` nên không cần ánh xạ. Video gốc từ `SumMe.zip` (ETH Zurich).
- Chia 5-fold theo video (`datasets/summe/splits_5fold_seed42.json`). F1 lấy người xem khớp nhất (`max`), nên không so trực tiếp với F1 của TVSum.

| F1 (%) | Spearman | Kendall | Coverage (%) | Thời gian train (s) | Số tham số |
|---|---|---|---|---|---|
| 42.72 ± 5.48 | -0.0956 | -0.0662 | 14.6 | 259.7 | 2 757 121 |

Baseline, hidden 256, 100 epoch, CPU. Lệnh: `python main.py dataset=summe`. Spearman và Kendall âm nhẹ: thứ hạng dự đoán không khớp với `gtscore`; nhóm chưa phân tích nguyên nhân.
