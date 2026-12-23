# Repo baseline: PGL-SUM

- URL: https://github.com/e-apostolidis/PGL-SUM
- Commit: 81d0d6d (Update README.md)
- Bài báo: Combining Global and Local Attention with Positional Encoding for Video Summarization, IEEE ISM 2021
- Giấy phép: chỉ dùng học thuật, phi thương mại; phải giữ thông báo bản quyền
  (Copyright 2021 E. Apostolidis, G. Balaouras, V. Mezaris, I. Patras / CERTH-ITI)

## Môi trường
- Python 3.8.10 (venv riêng, ngoài repo nhóm), PyTorch 1.7.1+cpu, numpy 1.20.2,
  h5py 2.10.0, tensorboard 2.4.1, protobuf 3.20.3, tensorboardX, tqdm
- Máy chạy: Windows, CPU (không có GPU)

## Dữ liệu
- File h5 và split có sẵn trong thư mục data/ của repo (nén .rar, giải nén bằng 7-Zip)
- TVSum: data/TVSum/eccv16_dataset_tvsum_google_pool5.h5; split: data/splits/tvsum_splits.json (5 split ngẫu nhiên 80/20)

## Lệnh chạy
python model/main.py --split_index 0 --n_epochs 200 --batch_size 40 --video_type TVSum
python evaluation/compute_fscores.py --path Summaries/PGL-SUM/exp1/TVSum/results/split0 --dataset TVSum --eval avg
python evaluation/exportTensorFlowLog.py <logs/split0> <logs/split0>
python evaluation/choose_best_epoch.py Summaries/PGL-SUM/exp1 TVSum

## Kết quả nguyên bản (TVSum, split 0, seed mặc định 12345)
- F1: 59.86 (epoch được chọn theo loss huấn luyện: [179])
- Thời gian huấn luyện: 1 giờ 1 phút 10 giây cho 200 epoch (CPU, khoảng 18 giây mỗi epoch)
- Tham chiếu README của tác giả (TVSum): Spearman 0.206, Kendall 0.157, 9.44 triệu tham số.
- Tham chiếu README của tác giả (TVSum): Spearman 0.206, Kendall 0.157, 9.44 triệu tham số.
  README không ghi F1; chưa đối chiếu F1 với bài báo.

## Lỗi gặp và cách xử lý
1. Python 3.8.10 không còn trên nguồn chính: cài bằng winget, chạy song song với 3.10.
2. Kích hoạt nhầm môi trường nên pip cài vào Python 3.10 (không tìm thấy torch 1.7.1):
   dùng Activate.ps1 của venv_pgl.
3. data_loader.py: đường dẫn h5/split theo máy tác giả (data/datasets/...), sửa 3 dòng cho khớp
   cấu trúc data/ trên máy.
4. File h5 nằm trong .rar: giải nén bằng 7-Zip.
5. Thiếu tensorboardX (README không liệt kê): pip install tensorboardX.
6. evaluation/compute_fscores.py: sửa đường dẫn h5 như mục 3.
7. evaluation/exportTensorFlowLog.py: comment dòng import tensorflow (không dùng) để khỏi cài TensorFlow.
8. evaluation/choose_best_epoch.py: đổi range(0, 5) thành range(0, 1) vì chỉ chạy split 0;
   dòng "Average Fscore" bị chia cho 5 nên lấy dòng "Split: 0" (59.86 = 11.972 x 5).
9. Khi dùng Tee-Object, PowerShell tô đỏ thanh tiến trình tqdm; chương trình vẫn chạy bình thường.

## Việc tiếp theo
Bọc phần mô hình vào src/models/pgl_sum.py theo giao diện chung (đầu vào (B, T, D), đầu ra (B, T)).


## Chốt repo (22/12/2026)

Chốt PGL-SUM làm repo baseline chính: đã chạy được bản gốc trên TVSum (F1 nguyên bản 59.86).
Không dùng DSNet, không phải đổi repo.

## Bọc model vào khung

- File: `src/models/pgl_sum.py` (đăng ký `@register_model("pgl_sum")`), cấu hình `configs/model/pgl_sum.yaml`,
  test `tests/test_models_pgl_sum.py`.
- Phần mô hình giữ nguyên từ `model/layers/attention.py` và `model/layers/summarizer.py`. Chỉ sửa: gộp import,
  bỏ qua đoạn rỗng khi video quá ngắn, thêm lớp bọc `PGLSum` (đầu vào (B, T, D), đầu ra (B, T)).
- `input_dim` lấy từ dữ liệu. Ràng buộc: `input_dim` chia hết cho `heads`, và `input_dim // num_segments` chia hết cho 4.
- Khởi tạo trọng số (xavier, bias 0.1) lấy từ `Solver.init_weights` của repo gốc, đặt trong `__init__` của model.

## Đối chiếu cách huấn luyện: repo gốc (solver.py, configs.py) và khung

| Mục | Repo gốc | Khung (mặc định) | Cách khớp / ghi chú |
|---|---|---|---|
| Optimizer | Adam | adam | Giống |
| Learning rate | 5e-5 | 1e-4 | `train.lr=5e-5` |
| Weight decay | 1e-5 (`l2_req`) | 0 | `train.weight_decay=1e-5` |
| Loss | MSELoss (dự đoán so với gtscore) | mse | Giống |
| Số epoch | 200 | 100 | `train.epochs=200` |
| Batch (số video mỗi lần cập nhật) | 40 (TVSum) | 8 | `train.batch_size=40` |
| Grad clip | 5.0 | 5.0 | Giống |
| Khởi tạo trọng số | xavier (gain sqrt 2), bias 0.1 | mặc định PyTorch | Đã đặt trong `__init__` của model |
| Seed | 12345 | 42 | Khác, ghi nhận |
| Cộng dồn gradient | Cộng tổng gradient của các video, rồi clip | Chia loss cho batch_size (trung bình), rồi clip | Khác tác dụng của clip; ghi nhận |
| Nhãn | gtscore trong h5, không chuẩn hóa trong code | min-max từng video | Đã kiểm tra 22/12: ở 5 video đầu của TVSum, gtscore lớn nhất 0.525 đến 0.70 (không phải 1.0), nên khung kéo giãn nhãn khác repo gốc; nếu F1 lệch thì thử tắt chuẩn hóa |
| Chọn epoch | Chọn theo loss huấn luyện (`choose_best_epoch.py`) | Epoch cuối | Khác; có thể làm F1 lệch |
| Số bước cập nhật mỗi epoch | int(số video train / batch_size) | Gom đủ batch_size video rồi cập nhật | Với khoảng 40 video train và batch 40: 1 bước mỗi epoch, giống nhau |

Lệnh dự kiến khi chạy TVSum fold 0 với cấu hình gần repo gốc (ngày 23/12):

    python main.py dataset=tvsum model=pgl_sum train.lr=5e-5 train.weight_decay=1e-5 train.epochs=200 train.batch_size=40 evaluation.fold=0


## 23/12/2026 So sánh F1 TVSum, split 0
| Cấu hình | F1 |
|---|---|
| Repo gốc, epoch chọn theo loss | 59.86 |
| Repo gốc, epoch cuối | 59.86 |
| Khung, fold 0, epoch cuối, seed 42 | 56.49 |

Khung: Spearman 0.3878, Kendall 0.2736, train 1829.7 s (CPU).
Lệch 3.37 điểm. Nguyên nhân có thể: khác seed (42 và 12345), chỉ có 10 video test,
khác cách tính (chưa kiểm chứng riêng từng yếu tố).
Spearman, Kendall cao hơn nhiều so với README repo gốc (0.206, 0.157), có thể do
khác cách tính, chưa so trực tiếp được.