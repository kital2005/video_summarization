# Mô hình và huấn luyện

## 1. Mô hình baseline: PGL-SUM
(Mô tả ngắn: attention toàn cục và cục bộ theo đoạn, mã hóa vị trí, fusion "add", hồi quy ra điểm [0,1]. Nguồn, commit, giấy phép.)

## 2. Cấu hình huấn luyện
(Bảng: optimizer, lr, weight decay, epochs, batch size, loss, clip, khởi tạo, seed, fold.)

## 3. Kết quả
(Bảng 5-fold: model, F1 trung bình ± độ lệch, Spearman, Kendall, thời gian train, số tham số; dán từ outputs/summary.md.)

## 4. So sánh
(pgl_sum so với mlp và baseline, cùng split và seed; so với số công bố và F1 repo gốc.)

## 5. Khác biệt so với repo gốc và hạn chế
(Bảng khác biệt trong NOTES.md; lưu ý cấu hình trong đề chỉ là minh họa, không phải siêu tham số tối ưu.)

## 6. Tái lập
(Các lệnh đã chạy, tên file split, seed, commit.)