# Tham số dòng lệnh

Khi chạy `dataset=tvsum model=baseline` có **63 tham số**: 38 tham số đang dùng ở Bài 1 và 25 tham số chừa sẵn cho các bài sau.
Mọi tham số đổi bằng `tên=giá_trị` trên dòng lệnh, hoặc sửa mặc định trong file ở cột "File" (trong `configs/`).

Số tham số cấu hình khác với số trọng số của mô hình (cột `num_params` trong bảng kết quả): BiLSTM 2 757 121, MLP 262 657, PGL-SUM 9 443 329.

## Tham số dùng ở Bài 1

| Tham số | Mặc định | Ý nghĩa | File |
|---|---|---|---|
| `seed` | `42` | hạt giống ngẫu nhiên khi khởi tạo và huấn luyện | `default.yaml` |
| `device` | `auto` | `auto`, `cpu` hoặc `cuda` | `default.yaml` |
| `modality` | `video` | loại đầu vào, Bài 1 chỉ hỗ trợ `video` | `default.yaml` |
| `dataset.name` | `tvsum` | tên bộ dữ liệu, chọn bằng `dataset=tvsum`, `summe` hoặc `dummy` | `dataset/tvsum.yaml` |
| `dataset.h5_path` | `datasets/tvsum/eccv16_dataset_tvsum_google_pool5.h5` | file đặc trưng | `dataset/tvsum.yaml` |
| `dataset.video_dir` | `datasets/tvsum/video` | thư mục video gốc | `dataset/tvsum.yaml` |
| `dataset.split_file` | `null` | file chia fold có sẵn; `null` thì chương trình tự chia theo `evaluation.folds` | `dataset/tvsum.yaml` |
| `dataset.feature_type` | `googlenet` | loại đặc trưng trong h5 | `dataset/tvsum.yaml` |
| `dataset.feature_dim` | `1024` | số chiều đặc trưng | `dataset/tvsum.yaml` |
| `dataset.eval_metric` | `avg` | cách gộp F1 giữa các người xem: `avg` (TVSum), `max` (SumMe) | `dataset/tvsum.yaml` |
| `dataset.cache` | `true` | nạp toàn bộ đặc trưng vào RAM | `dataset/tvsum.yaml` |
| `model.name` | `baseline` | tên mô hình, chọn bằng `model=baseline`, `mlp` hoặc `pgl_sum` | `model/baseline.yaml` |
| `model.hidden_dim` | `256` | số chiều ẩn | `model/baseline.yaml` |
| `model.num_layers` | `1` | số lớp LSTM | `model/baseline.yaml` |
| `model.dropout` | `0.2` | tỷ lệ dropout | `model/baseline.yaml` |
| `preprocess.name` | `none` | cách tiền xử lý, chọn bằng `preprocess=none`, `subsample`, `smooth`, `zscore` hoặc `minmax` | `preprocess/none.yaml` |
| `train.optimizer` | `adam` | `adam`, `adamw` hoặc `sgd` | `default.yaml` |
| `train.lr` | `0.0001` | learning rate | `default.yaml` |
| `train.weight_decay` | `0.0` | hệ số phạt trọng số lớn | `default.yaml` |
| `train.epochs` | `100` | số epoch | `default.yaml` |
| `train.batch_size` | `8` | số video cho mỗi lần cập nhật | `default.yaml` |
| `train.loss` | `mse` | `mse`, `l1` hoặc `bce` | `default.yaml` |
| `train.grad_clip` | `5.0` | ngưỡng cắt gradient, 0 là không cắt | `default.yaml` |
| `train.log_every` | `10` | số epoch giữa hai lần ghi loss vào log | `default.yaml` |
| `train.early_stopping.enabled` | `false` | bật early stopping | `default.yaml` |
| `train.early_stopping.patience` | `10` | số epoch chờ trước khi dừng | `default.yaml` |
| `train.early_stopping.min_delta` | `0.0` | mức giảm loss tối thiểu để tính là tốt hơn | `default.yaml` |
| `train.early_stopping.val_ratio` | `0.2` | phần video train tách làm validation | `default.yaml` |
| `evaluation.budget` | `0.15` | độ dài tối đa của bản tóm tắt so với video gốc | `default.yaml` |
| `evaluation.folds` | `5` | số fold, ví dụ 10 để chạy 10 fold | `default.yaml` |
| `evaluation.fold` | `-1` | chỉ chạy một fold; `-1` là chạy tất cả | `default.yaml` |
| `evaluation.split_seed` | `42` | hạt giống khi chia fold | `default.yaml` |
| `evaluation.export_video` | `true` | xuất video tóm tắt | `default.yaml` |
| `output.root` | `outputs` | thư mục kết quả | `default.yaml` |
| `output.save_checkpoint` | `true` | lưu trọng số mô hình | `default.yaml` |
| `output.save_predictions` | `true` | lưu điểm dự đoán | `default.yaml` |
| `output.save_videos` | `true` | cho phép lưu video tóm tắt, phải bật cùng `evaluation.export_video` | `default.yaml` |
| `output.max_videos_per_fold` | `2` | số video tóm tắt tối đa ở mỗi fold | `default.yaml` |

Mô hình và cách tiền xử lý khác có thêm tham số riêng:

| Tham số | Mặc định | Ý nghĩa | File |
|---|---|---|---|
| `model.num_segments` | `4` | số đoạn của attention cục bộ | `model/pgl_sum.yaml` |
| `model.heads` | `8` | số đầu attention toàn cục | `model/pgl_sum.yaml` |
| `model.attn_fusion` | `add` | cách hợp nhất attention: `add`, `mult`, `avg`, `max` | `model/pgl_sum.yaml` |
| `model.pos_enc` | `absolute` | loại mã hóa vị trí | `model/pgl_sum.yaml` |
| `model.init_type` | `xavier` | cách khởi tạo trọng số | `model/pgl_sum.yaml` |
| `preprocess.stride` | `2` | giữ 1 trong mỗi `stride` khung đã lấy mẫu | `preprocess/subsample.yaml` |
| `preprocess.window` | `5` | số khung lấy trung bình, số lẻ | `preprocess/smooth.yaml` |

## Tham số chừa cho các bài sau

Hiện phải giữ giá trị mặc định. Đổi giá trị của `model.*`, `distillation.*`, `selection.*`, `train.loss_weights.*` bên dưới thì
chương trình dừng và báo tên tham số chưa được triển khai. Ba tham số `dataset.text_*` chưa được đọc tới.

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `dataset.text_feature_type` | `roberta` | loại đặc trưng văn bản |
| `dataset.text_dim` | `768` | số chiều đặc trưng văn bản |
| `dataset.text_h5_path` | `null` | file đặc trưng văn bản |
| `model.representation.type` | `direct` | `direct` hoặc `agnostic_specific` |
| `model.representation.agnostic_dim` | `128` | số chiều biểu diễn chung |
| `model.representation.specific_dim` | `128` | số chiều biểu diễn đặc thù |
| `model.alignment.type` | `none` | `none` hoặc `adaptive_soft` |
| `model.alignment.temperature` | `0.07` | nhiệt độ khi căn chỉnh |
| `model.fusion.type` | `none` | `none` hoặc `adaptive_fusion` |
| `model.fusion.num_heads` | `4` | số đầu attention khi hợp nhất |
| `model.temporal.type` | `none` | `none` hoặc `temporal_gat` |
| `model.temporal.num_layers` | `2` | số lớp GAT |
| `model.temporal.num_heads` | `4` | số đầu GAT |
| `model.temporal.graph_k` | `5` | số láng giềng khi tạo đồ thị |
| `distillation.enabled` | `false` | bật chưng cất tri thức |
| `distillation.method` | `none` | thuật toán chưng cất |
| `distillation.teacher_ckpt` | `null` | checkpoint của mô hình Teacher |
| `distillation.temperature` | `4.0` | nhiệt độ chưng cất |
| `selection.method` | `knapsack` | `knapsack` hoặc `adaptive` |
| `selection.min_budget` | `0.1` | ngân sách nhỏ nhất của `adaptive` |
| `selection.max_budget` | `0.2` | ngân sách lớn nhất của `adaptive` |
| `train.loss_weights.task` | `1.0` | hệ số loss chính |
| `train.loss_weights.align` | `0.0` | hệ số loss căn chỉnh |
| `train.loss_weights.disentangle` | `0.0` | hệ số loss tách biểu diễn |
| `train.loss_weights.kd` | `0.0` | hệ số loss chưng cất |
