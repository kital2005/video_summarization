# Dữ liệu TVSum

| File | Nguồn | Đưa lên git |
|---|---|---|
| `eccv16_dataset_tvsum_google_pool5.h5` | repo PGL-SUM, `data/TVSum` | Không |
| `splits_5fold_seed42.json` | khung tự tạo, 5-fold theo video | Có |
| `tvsum_splits.json` | repo PGL-SUM, chỉ để đối chiếu repo gốc | Có |
| `video/*.mp4` | `tvsum50_ver_1_1.tgz` (github.com/yalesong/tvsum) | Không |
| `video_map.json` | tạo bởi `src/data/map_videos.py` | Có |

## Ánh xạ video

File h5 chỉ có khóa `video_1` ... `video_50`. Script `python src/data/map_videos.py` ghép mỗi khóa với
file video có số khung hình khớp `n_frames` (sai lệch tối đa 2), ghi `video_map.json` (khóa h5 ->
tên file gốc) rồi đổi tên video thành `video_N.mp4`. Đã ghép duy nhất được 50/50 video.
