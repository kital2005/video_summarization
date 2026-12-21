# Chia việc cho 3 thành viên (Bài 1)

Khung code đã có sẵn và chạy được trên dữ liệu giả. Việc của mỗi người bây giờ là:
**kiểm chứng phần của mình trên dữ liệu thật, hoàn thiện, và nắm rõ code của mình** để viết báo cáo
và giải thích khi cô hỏi. Mọi người đều phải đọc README trước.

| | Nhánh git | Thư mục sở hữu | Review code của |
| --- | --- | --- | --- |
| **A** Framework | `feat/A-framework` | `main.py`, `configs/default.yaml`, `src/experiment.py`, `src/utils/`, `experiments/`, `scripts/`, `README.md` | B |
| **B** Dữ liệu và đánh giá | `feat/B-data-eval` | `configs/dataset/`, `datasets/`, `src/data/`, `src/evaluation/` | C |
| **C** Mô hình và huấn luyện | `feat/C-model` | `configs/model/`, `src/models/`, `src/training/`, `src/features/` | A |

Quy tắc: chỉ sửa thư mục của mình; cần sửa chỗ khác thì nhắn người phụ trách hoặc mở pull request.
Giao diện giữa các module (README mục 7 và tài liệu phân công) chỉ đổi khi cả ba đồng ý.

## Quy trình git

```bash
git clone <URL-repo>
cd video_summarization
git checkout feat/A-framework          # đổi thành nhánh của bạn
# ... làm việc, commit nhỏ, message rõ ràng ...
git add -A && git commit -m "B: đọc h5 TVSum và kiểm tra khóa"
git push -u origin feat/B-data-eval
# mở Pull Request vào main trên GitHub; người review chéo duyệt rồi mới gộp
git pull origin main                   # kéo thay đổi mới về trước khi làm tiếp
```

Dữ liệu (h5, video), checkpoint và `outputs/` không đưa lên git (đã có `.gitignore`); để trên ổ chung.
Riêng file chia fold `datasets/<tên>/splits_5fold_seed42.json` **được commit** để mọi model dùng chung fold.

## Thành viên A: Framework và quản lý thí nghiệm

1. Chạy thử khung: `python scripts/make_dummy_data.py` rồi `python main.py dataset=dummy`. Đọc `main.py`,
   `src/experiment.py`, `src/utils/run_manager.py` cho tới khi giải thích được luồng chạy.
2. Tạo repo trên GitHub, mời hai bạn, đẩy cả 4 nhánh (`main` và 3 nhánh trên), bật yêu cầu pull request cho `main`.
3. Sau khi B và C tích hợp xong: chạy trên TVSum hai cấu hình khác nhau chỉ bằng tham số CLI,
   một lần `--multirun`, và chạy `model=mlp`. Kiểm tra mỗi lần chạy có thư mục `run_xxx` riêng.
4. Kiểm tra `outputs/summary.md` được cập nhật đúng; bổ sung kịch bản vào `experiments/` nếu cần.
5. Hoàn thiện README (cài đặt, chạy, thêm model); thử cài lại từ đầu trên một máy khác để xác nhận.
6. Gộp pull request, giữ nhật ký công việc chung.

Xong khi: đủ 4 tiêu chí kiểm tra của cô chạy được trên TVSum thật. Viết báo cáo: kiến trúc khung, CLI, quản lý thí nghiệm.

## Thành viên B: Dữ liệu và đánh giá

1. Đọc bài báo SumMe và TVSum. Tải file h5 TVSum (đặc trưng GoogLeNet) vào `datasets/tvsum/`,
   và video gốc vào `datasets/tvsum/video/` (đặt tên file theo `video_name` trong h5).
2. Chạy `python main.py dataset=tvsum train.epochs=2 evaluation.fold=0` để kiểm tra đọc dữ liệu thật.
   Sửa `src/data/` nếu tên khóa trong h5 khác. Commit file `splits_5fold_seed42.json` được tạo ra.
3. Kiểm thử độ đo trên dữ liệu thật: đưa `gtscore` làm điểm dự đoán thì F1 phải cao, điểm ngẫu nhiên thì F1 thấp.
   Ghi hai con số này vào báo cáo.
4. Kiểm tra video tóm tắt xem được và dài khoảng 15% video gốc.
5. Chốt cách tính Spearman và Kendall (so với `gtscore` trung bình, hay điểm từng người từ dữ liệu gốc TVSum)
   và ghi rõ trong README và báo cáo.

Xong khi: baseline chạy 5-fold trên TVSum thật ra F1, Spearman, Kendall và video tóm tắt. Viết báo cáo:
dữ liệu, giao thức chia fold, độ đo.

## Thành viên C: Mô hình và huấn luyện

1. Chọn một repo công bố có mã nguồn và hướng dẫn chạy (VASNet, DR-DSN hoặc SUM-GAN), clone và chạy nguyên bản,
   ghi lại F1 tham chiếu. Quá 1 ngày chưa chạy được thì đổi repo khác.
2. Bọc model của repo theo `src/models/_template.py`, đăng ký, tạo `configs/model/<tên>.yaml`
   (các bước ở README mục 7). Repo có cách huấn luyện riêng thì thêm trainer trong `src/training/`.
3. Chạy 5-fold trên TVSum, so sánh với F1 của repo gốc và với hai model có sẵn (`baseline`, `mlp`).
4. Kiểm tra thay model chỉ bằng `model=<tên>` mà không sửa `src/data/` hay `src/evaluation/`.

Xong khi: một model từ repo công bố chạy được trong khung trên TVSum. Viết báo cáo: phương pháp baseline,
huấn luyện, so sánh kết quả.

## Cả nhóm

- Họp 10 phút cuối mỗi ngày; mỗi người cập nhật nhật ký trong tài liệu phân công trước khi họp.
- Review chéo: A duyệt PR của B, B duyệt PR của C, C duyệt PR của A.
- Lịch chi tiết từng ngày nằm trong tài liệu phân công (link trong nhóm chat). Mốc 1 ngày 23/12:
  tích hợp vào `main`. Mốc 2 ngày 25/12: đóng băng code, tag `v1.0-rc`. Ngày 27/12: tổng hợp,
  rà soát và nộp cho cô.
