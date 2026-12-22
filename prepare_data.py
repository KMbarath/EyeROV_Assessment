"""Turn raw videos/photos in raw/<class>/ into person crops in data/<class>/."""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from common import CLASSES, crop_person

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def frames(path, every):
    if path.suffix.lower() in IMAGE_EXT:
        img = cv2.imread(str(path))
        if img is not None:
            yield 0, img
        return
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield i, frame
        i += 1
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--every", type=int, default=10, help="keep every Nth video frame")
    args = ap.parse_args()

    detector = YOLO("yolov8n.pt")
    for cls in CLASSES:
        out = Path(args.out) / cls
        out.mkdir(parents=True, exist_ok=True)
        count = 0
        for path in sorted(Path(args.raw, cls).glob("*")):
            if path.suffix.lower() not in IMAGE_EXT | VIDEO_EXT:
                continue
            for i, frame in frames(path, args.every):
                boxes = detector(frame, classes=[0], conf=0.5, verbose=False)[0].boxes.xyxy.tolist()
                if not boxes:
                    continue
                # keep the largest person, assumed to be the subject
                box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                # the text before "__" records the source, used for a leak-free split
                source = path.stem.replace("__", "_")
                crop_person(frame, box).save(out / f"{source}__{i:06d}.jpg")
                count += 1
        print(f"{cls}: {count} crops")


if __name__ == "__main__":
    main()
