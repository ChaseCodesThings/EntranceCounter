"""Run YOLO + ByteTrack (Ultralytics' built-in tracker) on video frames and feed people's
positions to a ZoneCounter. Used for video files and for the live browser webcam."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np
import supervision as sv

from counting import ZoneCounter, feet_y

PERSON = 0  # COCO class id for "person": dogs, balls, etc. are ignored


class FrameCounter:
    """Processes one frame at a time. Holds its own tracker state, so each video or webcam
    session needs its own FrameCounter (and its own YOLO model instance). Thread-safe, because
    the webcam calls process() from a background thread while the page reads the counts."""

    def __init__(self, model, counter: ZoneCounter, conf: float = 0.35, blur: bool = True,
                 max_width: int = 960):
        self.model, self.counter, self.conf, self.blur, self.max_width = model, counter, conf, blur, max_width
        self.events: list = []          # [(event, track_id, seconds)]
        self.lock = threading.Lock()
        self._first = True
        self._box = sv.BoxAnnotator(thickness=2)
        self._label = sv.LabelAnnotator(text_scale=0.5, text_color=sv.Color.BLACK)
        self._blur = sv.BlurAnnotator(kernel_size=35)  # privacy: people are shown blurred

    def process(self, frame: np.ndarray, t: float, draw: bool = True) -> tuple[np.ndarray, list]:
        """Detect and track people in one BGR frame at time t (seconds). Returns the annotated
        frame and any ENTRY/EXIT events. Frames are only displayed, never saved."""
        h, w = frame.shape[:2]
        if w > self.max_width:  # smaller frames run faster on a CPU-only server
            frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)))
            h, w = frame.shape[:2]
        result = self.model.track(frame, persist=not self._first, tracker="bytetrack.yaml",
                                  classes=[PERSON], conf=self.conf, verbose=False)[0]
        self._first = False
        dets = sv.Detections.from_ultralytics(result)
        new = []
        with self.lock:
            if dets.tracker_id is not None:
                for box, tid in zip(dets.xyxy, dets.tracker_id):
                    ev = self.counter.update(int(tid), feet_y(box), h, t)
                    if ev:
                        new.append((ev, int(tid), t))
                self.events += new
            entered, exited = self.counter.entered, self.counter.exited
        if draw:
            door_y, room_y = self.counter.lines(h)
            cv2.line(frame, (0, door_y), (w, door_y), (255, 255, 255), 2)
            cv2.line(frame, (0, room_y), (w, room_y), (0, 255, 0), 2)
            cv2.putText(frame, "DOOR LINE", (10, max(door_y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "ROOM LINE", (10, min(room_y + 22, h - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if dets.tracker_id is not None and len(dets):
                if self.blur:
                    frame = self._blur.annotate(frame, dets)
                frame = self._box.annotate(frame, dets)
                frame = self._label.annotate(frame, dets, labels=[f"#{t_} person" for t_ in dets.tracker_id])
            cv2.putText(frame, f"IN {entered}  OUT {exited}", (w - 230, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return frame, new

    def snapshot(self):
        with self.lock:
            return self.counter.entered, self.counter.exited, list(self.events)


@dataclass
class FrameResult:
    frame: np.ndarray
    events: list
    index: int
    total: int | None


def open_source(source) -> tuple[cv2.VideoCapture, float, int | None]:
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, (fps if fps > 0 else 30.0), (total if total > 0 else None)


def run(source, model, counter: ZoneCounter, conf: float = 0.35, draw: bool = True,
        max_width: int = 960, blur: bool = True) -> Iterator[FrameResult]:
    """Process a video file frame by frame. Time comes from the frame number, so results don't
    depend on how fast the computer is."""
    cap, fps, total = open_source(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {source!r}")
    fc = FrameCounter(model, counter, conf=conf, blur=blur, max_width=max_width)
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame, events = fc.process(frame, i / fps, draw=draw)
            yield FrameResult(frame, events, i, total)
            i += 1
    finally:
        cap.release()
