"""Measure counting accuracy on a video whose true entries and exits you counted by hand.

    python evaluate.py samples/demo.mp4 --true-in 7 --true-out 5 --door 0.40

Prints the app's counts next to the true counts and a simple accuracy score.
"""
import argparse

from ultralytics import YOLO

from counting import ZoneCounter
from tracker import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--true-in", type=int, required=True)
    ap.add_argument("--true-out", type=int, required=True)
    ap.add_argument("--door", type=float, default=0.40, help="door line position, 0-0.9 of frame height")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO input size (the live webcam uses 416)")
    args = ap.parse_args()

    counter = ZoneCounter(door_pct=args.door)
    model = YOLO("yolov8n.pt")
    for res in run(args.video, model, counter, conf=args.conf, draw=False, imgsz=args.imgsz):
        for ev, tid, t in res.events:
            print(f"{t:7.2f}s  {ev:5s}  person #{tid}")

    true_total = args.true_in + args.true_out
    errors = abs(counter.entered - args.true_in) + abs(counter.exited - args.true_out)
    accuracy = max(0.0, 1 - errors / true_total) if true_total else float("nan")
    print()
    print(f"           app  true")
    print(f"entries   {counter.entered:4d}  {args.true_in:4d}")
    print(f"exits     {counter.exited:4d}  {args.true_out:4d}")
    print(f"count accuracy: {accuracy:.0%}  (1 - total miscount / true crossings)")


if __name__ == "__main__":
    main()