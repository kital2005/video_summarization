"""Doi ten video TVSum thanh video_N.mp4 theo so khung hinh, luu bang anh xa."""
import glob, json, os
import cv2, h5py

VIDEO = "datasets/tvsum/video"
OUT = "datasets/tvsum/video_map.json"
h = h5py.File("datasets/tvsum/eccv16_dataset_tvsum_google_pool5.h5")
frames = {p: int(cv2.VideoCapture(p).get(cv2.CAP_PROP_FRAME_COUNT)) for p in glob.glob(VIDEO + "/*.mp4")}
pairs = {}
for k in h:
    n = int(h[k]["n_frames"][()])
    m = [p for p, f in frames.items() if abs(f - n) <= 2]
    assert len(m) == 1, f"{k}: khong ghep duy nhat {m}"
    pairs[k] = m[0]
assert len(set(pairs.values())) == len(pairs), "co video bi ghep hai lan"
if all(os.path.basename(p) == k + ".mp4" for k, p in pairs.items()):
    raise SystemExit("Da doi ten roi, khong lam gi.")
mapping = {k: os.path.basename(p) for k, p in pairs.items()}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(mapping, f, indent=2)
for k, p in pairs.items():
    os.rename(p, os.path.join(VIDEO, k + ".mp4"))
print("Da doi ten", len(pairs), "video, bang anh xa:", OUT)
