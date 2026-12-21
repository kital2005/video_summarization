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
  README không ghi F1; F1 tham chiếu lấy từ bài báo [điền số sau khi đối chiếu].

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