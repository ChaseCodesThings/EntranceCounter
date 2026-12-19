"""Compare counting strategies on hand-counted clips.

Name each clip with its true counts, e.g. clips/clip1_in4_out3.mp4, then:
    python compare.py clips/*.mp4 --door 0.40

Detection and tracking run once per clip; every strategy then replays the same tracks, both
for people only (this project) and for any detected object (a generic counter).
"""
import argparse
import re
from pathlib import Path

import cv2
from ultralytics import YOLO

from strategies import STRATEGIES

PERSON = 0


def get_tracks(path, model, conf):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracks, height, i = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        height = frame.shape[0]
        r = model.track(frame, persist=i > 0, tracker="bytetrack.yaml", conf=conf, verbose=False)[0]
        rows = []
        if r.boxes is not None and r.boxes.id is not None:
            for box, tid, cls in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(), r.boxes.cls.int().tolist()):
                rows.append((tid, cls, box[3]))
        tracks.append(rows)
        i += 1
    cap.release()
    return tracks, height, fps


def truth_from_name(path):
    m = re.search(r"in(\d+)_out(\d+)", Path(path).stem)
    if not m:
        raise SystemExit(f"{path}: name it like clip1_in4_out3.mp4 with the true counts")
    return int(m.group(1)), int(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--door", type=float, default=0.40)
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()
    model = YOLO("yolov8n.pt")

    totals = {}  # (strategy, filter) -> [errors, true crossings]
    for clip in args.clips:
        t_in, t_out = truth_from_name(clip)
        tracks, h, fps = get_tracks(clip, model, args.conf)
        people = [[r for r in f if r[1] == PERSON] for f in tracks]
        print(f"\n{Path(clip).name}  (true: in {t_in}, out {t_out})")
        for name, fn in STRATEGIES.items():
            for label, tr in (("people only", people), ("any object", tracks)):
                kw = {"line_pct": args.door + 0.05} if name == "single line" else {"door_pct": args.door}
                e, x = fn(tr, h, fps, **kw)
                err = abs(e - t_in) + abs(x - t_out)
                acc = totals.setdefault((name, label), [0, 0])
                acc[0] += err; acc[1] += t_in + t_out
                print(f"  {name:24s} {label:12s} in {e:3d}  out {x:3d}  miscounts {err}")

    print("\nOverall (accuracy = 1 - miscounts / true crossings)")
    base = totals[("single line", "any object")]
    base_acc = max(0, 1 - base[0] / base[1])
    for (name, label), (err, n) in totals.items():
        acc = max(0, 1 - err / n)
        cut = f"{(1 - err / base[0]):.0%} fewer miscounts" if base[0] else "baseline had no miscounts"
        print(f"  {name:24s} {label:12s} accuracy {acc:5.0%}   vs. generic single line: {cut}")
    print(f"\nGeneric baseline (single line, any object): {base_acc:.0%}")


if __name__ == "__main__":
    main()
