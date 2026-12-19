"""Run YOLO + ByteTrack (Ultralytics' built-in tracker) over a video and feed people's
positions to a ZoneCounter."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np
import supervision as sv

from counting import ZoneCounter, feet_y

PERSON = 0  # COCO class id for "person": dogs, balls, etc. are ignored


@dataclass
class FrameResult:
    frame: np.ndarray          # annotated BGR frame
    events: list               # [(event, track_id, seconds_into_video)]
    index: int
    total: int | None          # total frames for files, None for a live camera


def open_source(source) -> tuple[cv2.VideoCapture, float, int | None]:
    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not isinstance(source, int) else None
    return cap, (fps if fps > 0 else 30.0), (total if total and total > 0 else None)


def run(source, model, counter: ZoneCounter, conf: float = 0.35, draw: bool = True,
        max_width: int = 960, blur: bool = True) -> Iterator[FrameResult]:
    """Yield one FrameResult per frame. Frames are only displayed, never saved; with blur=True
    each detected person is blurred on screen. For files, time comes from the frame number, so
    results don't depend on how fast the computer is; for a camera, from the wall clock."""
    cap, fps, total = open_source(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source {source!r}")
    box_an = sv.BoxAnnotator(thickness=2)
    blur_an = sv.BlurAnnotator(kernel_size=35)  # privacy: people are shown blurred
    label_an = sv.LabelAnnotator(text_scale=0.5, text_color=sv.Color.BLACK)
    start, i = time.time(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w > max_width:  # smaller frames run faster on a CPU-only server
                frame = cv2.resize(frame, (max_width, int(h * max_width / w)))
                h, w = frame.shape[:2]
            t = i / fps if total is not None else time.time() - start
            # ByteTrack via Ultralytics' built-in tracker; persist=False on the first frame
            # starts a fresh tracker for each new video.
            result = model.track(frame, persist=i > 0, tracker="bytetrack.yaml", classes=[PERSON],
                                 conf=conf, verbose=False)[0]
            dets = sv.Detections.from_ultralytics(result)
            if dets.tracker_id is None:  # no tracked people in this frame
                dets = sv.Detections.empty()
                dets.tracker_id = np.array([], dtype=int)
            events = []
            for box, tid in zip(dets.xyxy, dets.tracker_id):
                ev = counter.update(int(tid), feet_y(box), h, t)
                if ev:
                    events.append((ev, int(tid), t))
            if draw:
                door_y, room_y = counter.lines(h)
                cv2.line(frame, (0, door_y), (w, door_y), (255, 255, 255), 2)
                cv2.line(frame, (0, room_y), (w, room_y), (0, 255, 0), 2)
                cv2.putText(frame, "DOOR LINE", (10, max(door_y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "ROOM LINE", (10, min(room_y + 22, h - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                if blur and len(dets):
                    frame = blur_an.annotate(frame, dets)
                frame = box_an.annotate(frame, dets)
                frame = label_an.annotate(frame, dets, labels=[f"#{t_} person" for t_ in dets.tracker_id])
                cv2.putText(frame, f"IN {counter.entered}  OUT {counter.exited}", (w - 230, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            yield FrameResult(frame, events, i, total)
            i += 1
    finally:
        cap.release()
