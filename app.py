"""Entrance Tracker: counts people entering and leaving a doorway with YOLO + ByteTrack.

Run locally:  streamlit run app.py
"""
import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

from counting import ZoneCounter
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer
import av

from tracker import FrameCounter, open_source, run

RTC = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

SAMPLE = Path(__file__).parent / "samples" / "demo.mp4"

st.set_page_config(page_title="Entrance Tracker", layout="wide")


@st.cache_resource
def load_model():
    """Shared model for video files (each run starts a fresh tracker)."""
    return YOLO("yolov8n.pt")


st.title("Entrance Tracker")
st.caption("Counts people walking in and out of a doorway and tracks how many are inside. YOLOv8 finds "
           "people, ByteTrack follows each one, and two tripwires split the frame into outside, doorway and "
           "inside, so people who linger in the doorway or turn back aren't counted. No facial recognition: "
           "people are blurred on screen, video is never saved, and only counts and times are logged.")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1. Video")
    options = (["Sample video"] if SAMPLE.exists() else []) + ["Upload a video", "Live webcam"]
    choice = st.radio("Source", options, label_visibility="collapsed")
    source = None
    if choice == "Sample video":
        source = str(SAMPLE)
    elif choice == "Upload a video":
        up = st.file_uploader("MP4, MOV or AVI, ideally under a minute", type=["mp4", "mov", "avi", "m4v"])
        if up is not None:
            if st.session_state.get("upload_name") != up.name:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
                tmp.write(up.getbuffer())
                tmp.close()
                st.session_state["upload_path"], st.session_state["upload_name"] = tmp.name, up.name
            source = st.session_state["upload_path"]
        st.caption("Best results: camera facing the doorway, people walking toward or away from it.")
    else:
        source = "webcam"
        st.caption("Press START under the video and allow camera access when your browser asks. "
                   "Point the camera at a doorway.")

    st.header("2. Doorway")
    door_pct = st.slider("Door line (fraction of frame height from the top)", 0.0, 0.90, 0.40, 0.01,
                         help="People above the white line are outside. The green line, a fixed 10% lower, "
                              "marks the inside. Line the gap up with the doorway threshold.")
    st.header("3. Settings")
    capacity = st.number_input("Room capacity (0 = no limit)", 0, 10000, 0,
                               help="Shows a warning when the number of people inside goes over this.")
    already_inside = st.number_input("People already inside at the start", 0, 10000, 0)
    blur = st.toggle("Blur people (privacy)", value=True,
                     help="People are blurred on screen. Video is never saved; only counts and times are logged.")
    st.header("4. Run")
    start = st.button("Start counting", type="primary", width="stretch",
                      disabled=source is None or source == "webcam",
                      help="For the live webcam, use the START button under the video instead.")

# ---------------------------------------------------------------- main area
col_video, col_stats = st.columns([2, 1])
video_slot = col_video.empty()
progress = col_video.empty()
with col_stats:
    m1, m2, m3 = st.columns(3)
    in_slot, out_slot, occ_slot = m1.empty(), m2.empty(), m3.empty()
    alert_slot = st.empty()
    st.subheader("Activity log")
    log_slot = st.empty()
    download_slot = st.empty()


def show_metrics(c):
    inside = max(already_inside + c.entered - c.exited, 0)
    in_slot.metric("Entered", c.entered)
    out_slot.metric("Exited", c.exited)
    occ_slot.metric("Inside now", inside)
    if capacity and inside > capacity:
        alert_slot.error(f"Over capacity: {inside} inside, limit {capacity}.")
    elif capacity and inside >= 0.9 * capacity:
        alert_slot.warning(f"Near capacity: {inside} of {capacity}.")
    else:
        alert_slot.empty()


def show_log(events):
    if events:
        df = pd.DataFrame(events, columns=["Event", "Person", "Time (s)"])
        df["Person"] = "#" + df["Person"].astype(str)
        df["Time (s)"] = df["Time (s)"].round(1)
        log_slot.dataframe(df.iloc[::-1], hide_index=True, width="stretch", height=300)
        return df
    log_slot.caption("No crossings yet.")
    return None


counter = ZoneCounter(door_pct=door_pct)
show_metrics(counter)

if source == "webcam":
    # One FrameCounter (with its own model and tracker) per browser session and door setting.
    key = ("live", door_pct, blur)
    if st.session_state.get("live_key") != key:
        st.session_state["live_key"] = key
        st.session_state["live"] = FrameCounter(YOLO("yolov8n.pt"), ZoneCounter(door_pct=door_pct), blur=blur, max_width=640)
        st.session_state["live_start"] = time.time()
    live: FrameCounter = st.session_state["live"]
    t0 = st.session_state["live_start"]

    def on_frame(frame: av.VideoFrame) -> av.VideoFrame:
        img, _ = live.process(frame.to_ndarray(format="bgr24"), time.time() - t0)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    with col_video:
        ctx = webrtc_streamer(key="entrance-cam", mode=WebRtcMode.SENDRECV, rtc_configuration=RTC,
                              video_frame_callback=on_frame, async_processing=True,
                              media_stream_constraints={"video": {"width": 640}, "audio": False})
    counter = live.counter
    if ctx.state.playing:
        while ctx.state.playing:  # refresh the counts while the camera is on
            entered, exited, events = live.snapshot()
            show_metrics(counter)
            show_log(events)
            time.sleep(0.5)
    else:
        show_metrics(counter)
        df = show_log(live.snapshot()[2])
        if df is not None:
            download_slot.download_button("Download log (CSV)", df.to_csv(index=False), "entrance_log.csv",
                                          width="stretch")
elif source is None:
    video_slot.info("Choose a video in the sidebar to get started.")
elif not start:
    # Preview the first frame with the tripwires so the door line can be lined up first.
    if isinstance(source, str):
        cap, _, _ = open_source(source)
        ok, frame = cap.read()
        cap.release()
        if ok:
            h, w = frame.shape[:2]
            d, r = counter.lines(h)
            cv2.line(frame, (0, d), (w, d), (255, 255, 255), 3)
            cv2.line(frame, (0, r), (w, r), (0, 255, 0), 3)
            video_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="Preview: adjust the door line, then press Start counting.")
    show_log(st.session_state.get("last_events", []))
else:
    model = load_model()
    events = []
    try:
        for res in run(source, model, counter, blur=blur):
            video_slot.image(cv2.cvtColor(res.frame, cv2.COLOR_BGR2RGB))
            if res.total:
                progress.progress(min(res.index / res.total, 1.0), text=f"Frame {res.index} of {res.total}")
            if res.events:
                events += res.events
                show_metrics(counter)
                show_log(events)
    except RuntimeError as e:
        video_slot.error(f"{e}. Try a different file (MP4 works best).")
    progress.empty()
    st.session_state["last_events"] = events
    df = show_log(events)
    show_metrics(counter)
    col_video.success(f"Done: {counter.entered} entered, {counter.exited} exited.")
    if df is not None:
        download_slot.download_button("Download log (CSV)", df.to_csv(index=False), "entrance_log.csv",
                                      width="stretch")
