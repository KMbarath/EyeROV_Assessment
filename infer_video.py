"""Detect and track people in a video, then label each as standing or walking."""
import argparse
import math
from collections import defaultdict, deque

import cv2
import torch
from ultralytics import YOLO

from common import CLASSES, ActivityNet, crop_person, get_transform

MOTION_SPEED_THRESHOLD = 0.35  # body heights per second
MOTION_WALKING_PROBABILITY = 0.8


def track_motion_speed(history, frame_index, box, fps):
    x1, y1, x2, y2 = box
    current = (frame_index, (x1 + x2) / 2, y2, max(y2 - y1, 1))
    history.append(current)
    while history and (frame_index - history[0][0]) / fps > 2:
        history.popleft()

    candidates = [
        sample for sample in history
        if 0.6 <= (frame_index - sample[0]) / fps <= 1.5
    ]
    if not candidates:
        return 0

    previous = min(
        candidates,
        key=lambda sample: abs((frame_index - sample[0]) / fps - 1),
    )
    elapsed = (frame_index - previous[0]) / fps
    body_height = (previous[3] + current[3]) / 2
    distance = math.hypot(current[1] - previous[1], current[2] - previous[2])
    return distance / body_height / elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video path, or 0 for webcam")
    ap.add_argument("--weights", default="model.pt")
    ap.add_argument("--output", default="output.mp4")
    ap.add_argument("--show", action="store_true", help="live window, q to quit")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ActivityNet()
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device).eval()
    tf = get_transform()
    detector = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer, smooth = None, {}
    motion = defaultdict(deque)
    frame_index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        boxes = detector.track(frame, classes=[0], conf=0.4, persist=True, verbose=False)[0].boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        canvas = frame.copy()
        for box, track_id in zip(boxes.xyxy.tolist(), ids):
            x = tf(crop_person(frame, box)).unsqueeze(0).to(device)
            with torch.no_grad():
                p = model(x).softmax(1)[0, 1].item()
            if track_id is not None:
                p = 0.8 * smooth.get(track_id, p) + 0.2 * p  # reduces flicker
                speed = track_motion_speed(motion[track_id], frame_index, box, fps)
                if speed >= MOTION_SPEED_THRESHOLD:
                    p = max(p, MOTION_WALKING_PROBABILITY)
                smooth[track_id] = p
            label = int(p >= 0.5)
            text = f"{CLASSES[label]} {p if label else 1 - p:.0%}"
            color = (0, 165, 255) if label else (0, 200, 0)
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(canvas, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if writer is None:
            h, w = canvas.shape[:2]
            writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(canvas)
        frame_index += 1
        if args.show:
            cv2.imshow("activity", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
        print(f"Saved {args.output}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
