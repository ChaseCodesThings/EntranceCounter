# Entrance Tracker

Counts people walking in and out of a doorway, and how many are inside, from an ordinary
(non-overhead) camera. Built with YOLOv8, ByteTrack and Streamlit.

**Live demo:** https://entrancetracker.streamlit.app/ — choose **Live webcam** and press START (your browser asks for camera access), or use the sample video.

![demo](docs/demo.gif)

## How it works

1. **Detect:** YOLOv8 finds people in each frame. Only the "person" class is kept, so balls, pets and
   other objects are never counted.
2. **Track:** ByteTrack follows each person from frame to frame by position and motion, giving them a
   temporary ID. No facial recognition: the tracker never knows who anyone is.
3. **Count with three zones:** two tripwires split the frame into **outside**, a **doorway** zone, and
   **inside**. The system remembers the last side each person fully stood on and counts only when they
   reach the opposite side. Lingering in the doorway, or stepping in and turning back, is never counted;
   a 3-second cooldown stops double counts from jitter.
4. **Occupancy:** "inside now" = people at the start + entries − exits, with an optional capacity alert.

## Privacy by design

- People are blurred on screen (on by default).
- Video is never saved. The log holds only event type, time and a temporary track ID.
- No faces, names or images are stored.

## Results

Measured on hand-counted clips (`python compare.py clips/*.mp4`). Each strategy replays the same tracks.

| Strategy | People only | Any object |
|---|---|---|
| Single line (generic approach) | [ ] | [ ] |
| Three zones (original) | [ ] | [ ] |
| Three zones (with doorway fix) | [ ] | [ ] |

Accuracy = 1 − (miscounted crossings / true crossings). [Clip descriptions and failure analysis.]

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                      # 11 tests, no camera or GPU needed
streamlit run app.py
```

Measure accuracy on your own clip:
```bash
python evaluate.py clip.mp4 --true-in 4 --true-out 3 --door 0.40
```

## Files

| File | What it does |
|---|---|
| `counting.py` | The three-zone counting logic (no UI; unit-tested) |
| `tracker.py` | Runs YOLO + ByteTrack on a video or camera and feeds the counter |
| `app.py` | Streamlit interface: sample video, upload, or live browser webcam (WebRTC); live counts, occupancy, log export |
| `strategies.py`, `compare.py` | Single-line vs. three-zone comparison on hand-counted clips |
| `evaluate.py` | Accuracy on one clip |

## Limitations

- People crossing very close together can swap IDs or merge into one box.
- Long occlusions (over about a second) restart a person's ID; the first sighting never counts, which
  keeps most of these harmless, but a restart inside the doorway can miss a crossing.
- The door line is set by hand for each camera.
- Runs on CPU; frame rate depends on the machine.
- The live webcam uses WebRTC. Some strict networks (school or office Wi-Fi) block it without a relay (TURN) server.
