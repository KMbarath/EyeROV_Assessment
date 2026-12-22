"""Download the public dataset and write person crops to data/<class>/.

Source: github.com/AryaSree-git/Standing-walking-classifier, whose README says the
images come from "Human Activity Detection" on Roboflow Universe, CC BY 4.0.
"""
import re
import subprocess
from pathlib import Path

import cv2
from ultralytics import YOLO

from common import CLASSES, crop_person

REPO = "https://github.com/AryaSree-git/Standing-walking-classifier"

# Who appears in each clip (clip = image number // 100), identified by eye.
# Similar-looking people are merged, so one person cannot be on both sides of a split.
PEOPLE = {
    "standing": {"olive": [1, 20, 21], "blacktee": [5, 6, 7, 8], "headscarf": [9, 10],
                 "shirt": [30, 31, 32], "green": [40, 41]},
    "walking": {"olive": [1, 2, 3, 4, 5, 6, 7], "blacktee": [13, 14, 15],
                "headscarf": [16, 18, 19], "shirt": [8, 9]},
}


def main():
    if not Path("source").exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO, "source"], check=True)
    detector = YOLO("yolov8n.pt")
    for cls in CLASSES:
        out = Path("data", cls)
        out.mkdir(parents=True, exist_ok=True)
        person_of = {clip: name for name, clips in PEOPLE[cls].items() for clip in clips}
        count = 0
        for path in sorted(Path("source", cls).glob("*.jpg")):
            number = int(re.search(r"-(\d+)_", path.name).group(1))
            frame = cv2.imread(str(path))
            boxes = detector(frame, classes=[0], conf=0.5, verbose=False)[0].boxes.xyxy.tolist()
            if not boxes:
                print("no person found:", path.name)
                continue
            box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            crop_person(frame, box).save(out / f"{person_of[number // 100]}__{number}.jpg")
            count += 1
        print(f"{cls}: {count} crops")


if __name__ == "__main__":
    main()
