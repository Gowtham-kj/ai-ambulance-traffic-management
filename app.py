"""AI-Based Ambulance Traffic Management & Reporting System (Streamlit Dashboard)."""

from __future__ import annotations

import os
import tempfile
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from audio_alert import beep_wav
from detector import detect_ambulances, load_model, make_thumbnail, resolve_weights_path
from reporting import (
    build_html_report,
    clear_persisted_reports,
    load_incident_df,
    load_notifications,
    record_incident_and_notify,
)
from traffic_controller import (
    LANES,
    clear_emergency_corridor,
    init_traffic_state,
    render_intersection_html,
    step_normal_cycle,
    tick_traffic_state,
    trigger_emergency_corridor,
)

st.set_page_config(
    page_title="AI Ambulance Traffic Management",
    page_icon="🚑",
    layout="wide",
)

st.title("🚑 AI-Based Ambulance Traffic Management & Reporting")
st.caption(
    "Real-time YOLOv8 ambulance detection, smart 4-way Green Corridor preemption, "
    "siren beep & toast alerts, and persistent incident reporting."
)

# ================================================================= session state
st.session_state.setdefault("alert_log", [])  # newest first (in-memory thumbnails)
st.session_state.setdefault("last_alert", 0.0)
init_traffic_state()

# ================================================================= sidebar
st.sidebar.header("⚙️ AI Detection Model")
model_path_input = st.sidebar.text_input("Path to YOLOv8 weights", "best.pt")
conf_thres = st.sidebar.slider("Confidence threshold", 0.10, 0.95, 0.50, 0.05)

resolved_weights = resolve_weights_path(model_path_input)
if resolved_weights is None:
    uploaded_weights = st.sidebar.file_uploader(
        "Upload best.pt weights", type=["pt"], key="weights_upload"
    )
    if uploaded_weights is not None:
        local_pt = os.path.join(os.path.dirname(__file__), "best.pt")
        with open(local_pt, "wb") as f:
            f.write(uploaded_weights.read())
        resolved_weights = local_pt
        st.sidebar.success("Saved best.pt to project folder.")

st.sidebar.header("🚦 Traffic Controller")
default_lane = st.sidebar.selectbox("Assigned Camera Lane", LANES, index=0)
cycle_sec = st.sidebar.number_input("Normal signal cycle (sec)", 5, 120, 12)
clearance_sec = st.sidebar.number_input("Green corridor duration (sec)", 5, 120, 15)

st.sidebar.header("🔔 Alerts & Notifications")
sound_on = st.sidebar.checkbox("Play siren beep sound", value=True)
toast_on = st.sidebar.checkbox("Show popup notifications", value=True)
cooldown = st.sidebar.number_input("Log new alert cooldown (sec)", 1, 600, 10)
webhook_url = st.sidebar.text_input(
    "Optional Webhook URL (e.g. ntfy/Discord)",
    value="",
    placeholder="https://ntfy.sh/your-topic",
)

if st.sidebar.button("🗑️ Clear all alerts & reports"):
    st.session_state.alert_log = []
    st.session_state.last_alert = 0.0
    clear_persisted_reports()
    clear_emergency_corridor()
    st.sidebar.success("Cleared session alerts and persisted reports.")

# Tick traffic state on each rerun
traffic_state = tick_traffic_state(cycle_seconds=int(cycle_sec))

# ================================================================= live slots
banner_slot = st.empty()
sound_slot = st.empty()
traffic_slot = st.empty()
panel_slot = st.empty()


def render_traffic_panel() -> None:
    """Render the live 4-way intersection traffic lights and status."""
    state = st.session_state["traffic_state"]
    with traffic_slot.container():
        st.subheader(f"🚦 Smart Intersection Signal Control — {state['junction']}")
        if state["mode"] == "EMERGENCY":
            st.error(
                f"🚨 **EMERGENCY PREEMPTION ACTIVE** — {state['last_action']} "
                f"(Updated {state['last_updated']})"
            )
        else:
            st.info(
                f"🟢 **NORMAL CYCLE** — {state['last_action']} "
                f"(Updated {state['last_updated']})"
            )
        st.markdown(render_intersection_html(state), unsafe_allow_html=True)


def render_kpi_panel() -> None:
    """Render KPIs and recent visual alert thumbnails."""
    log = st.session_state.alert_log
    df_all = load_incident_df()
    state = st.session_state["traffic_state"]
    with panel_slot.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Session Alerts", len(log))
        c2.metric("Recorded Incidents (Total)", len(df_all))
        c3.metric("Signal Overrides", state["override_count"])
        c4.metric(
            "Last Confidence",
            f"{log[0]['conf']:.2f}" if log else "—",
            delta=log[0]["lane"] if log else None,
        )
        if log:
            st.subheader("🕒 Recent Detection Snapshots")
            cols = st.columns(4)
            for i, a in enumerate(log[:8]):
                with cols[i % 4]:
                    st.image(a["image"], use_container_width=True)
                    st.caption(
                        f"{a['time']} · {a['lane']} Lane · {a['source']} · "
                        f"{a['count']}× · conf {a['conf']:.2f}"
                    )


def show_banner(lane: str, count: int, conf: float) -> None:
    banner_html = (
        '<div style="background:linear-gradient(90deg,#991b1b,#dc2626);color:white;'
        'padding:18px;border-radius:12px;text-align:center;font-size:26px;font-weight:800;'
        'border:2px solid #fca5a5;margin-bottom:10px;">'
        f'🚨 AMBULANCE DETECTED ON {lane.upper()} LANE — GREEN CORRIDOR ACTIVATED 🚨<br>'
        '<span style="font-size:15px;font-weight:500;">'
        f'{count} vehicle(s) detected · Max confidence {conf:.2f} · Cross-traffic signals set to RED'
        '</span>'
        '</div>'
    )
    banner_slot.markdown(banner_html, unsafe_allow_html=True)


def clear_banner() -> None:
    banner_slot.empty()


def trigger_emergency_response(
    frame_bgr: np.ndarray,
    count: int,
    conf: float,
    source: str,
    lane: str,
    force_alert: bool = False,
) -> None:
    """Activate signal preemption, show banner, play beep, and log report/notifications."""
    show_banner(lane, count, conf)
    state, _ = trigger_emergency_corridor(
        lane=lane,
        clearance_seconds=int(clearance_sec),
        count=count,
        conf=conf,
    )
    render_traffic_panel()

    now = time.time()
    if not force_alert and (now - st.session_state.last_alert < cooldown):
        return
    st.session_state.last_alert = now

    thumb = make_thumbnail(frame_bgr, width=400)
    st.session_state.alert_log.insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "lane": lane,
            "source": source,
            "count": count,
            "conf": conf,
            "image": thumb,
        },
    )
    del st.session_state.alert_log[20:]

    signal_action = f"EMERGENCY GREEN on {lane} Lane ({clearance_sec}s); Cross-lanes RED"
    record_incident_and_notify(
        lane=lane,
        source=source,
        count=count,
        conf=conf,
        signal_action=signal_action,
        webhook_url=webhook_url,
    )

    if sound_on:
        sound_slot.audio(beep_wav(), format="audio/wav", autoplay=True)

    if toast_on and hasattr(st, "toast"):
        st.toast(
            f"🚨 Ambulance on {lane} Lane ({conf:.2f}) — Green Corridor & Notifications Sent!",
            icon="🚑",
        )

    render_kpi_panel()


# Initial render of traffic panel + KPIs
render_traffic_panel()

ctrl_col1, ctrl_col2, _ = st.columns([1, 1, 3])
with ctrl_col1:
    if st.button("⏭️ Step Normal Signal"):
        step_normal_cycle()
        clear_banner()
        render_traffic_panel()
with ctrl_col2:
    if st.button("🟢 Clear Emergency Override"):
        clear_emergency_corridor()
        clear_banner()
        render_traffic_panel()

render_kpi_panel()

# ================================================================= model check
model = None
if resolved_weights is not None:
    model = load_model(resolved_weights)
else:
    st.warning(
        "⚠️ `best.pt` not found. Place your trained **best.pt** in the project folder "
        "(`C:\\Users\\sinch\\.gemini\\antigravity\\scratch\\ai-ambulance-traffic-management\\best.pt`), "
        "enter its path in the sidebar, or upload it in the sidebar. "
        "You can still use the **Traffic Simulator** and **Reports** tabs right away."
    )

# ================================================================= tabs
tab_img, tab_vid, tab_cam, tab_sim, tab_rep = st.tabs(
    [
        "🖼️ Image Detection",
        "🎬 Video CCTV",
        "📷 Live Webcam",
        "🚦 Traffic Simulator",
        "📊 Reports & Notifications",
    ]
)

with tab_img:
    st.subheader("Image Detection & Signal Preemption")
    img_lane = st.selectbox("Select Camera Lane for Image", LANES, index=LANES.index(default_lane), key="img_lane")
    up = st.file_uploader("Upload a traffic/road image", type=["jpg", "jpeg", "png"], key="img")
    if up:
        if model is None:
            st.error("Load `best.pt` weights first to run AI detection.")
        else:
            img = np.array(Image.open(up).convert("RGB"))
            annotated, count, max_conf, dets = detect_ambulances(
                model, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), conf_thres
            )
            c1, c2 = st.columns(2)
            c1.image(img, caption="Original Feed", use_container_width=True)
            c2.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption=f"AI Detections: {count}",
                use_container_width=True,
            )
            if count:
                trigger_emergency_response(
                    annotated, count, max_conf, up.name, img_lane, force_alert=True
                )
                st.success(
                    f"Detected {count} ambulance(s) on **{img_lane} Lane** "
                    f"(max confidence {max_conf:.2f}). Green Corridor activated & incident logged."
                )
            else:
                clear_banner()
                st.info(f"No ambulance detected on {img_lane} Lane. Normal traffic signal continues.")

with tab_vid:
    st.subheader("CCTV Video Stream Detection")
    vid_lane = st.selectbox("Select Camera Lane for Video", LANES, index=LANES.index(default_lane), key="vid_lane")
    upv = st.file_uploader("Upload a traffic video", type=["mp4", "avi", "mov", "mkv"], key="vid")
    if upv and st.button("▶️ Run AI Detection on Video"):
        if model is None:
            st.error("Load `best.pt` weights first to run AI detection.")
        else:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(upv.read())
            tfile.close()
            cap = cv2.VideoCapture(tfile.name)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            frame_slot, bar = st.empty(), st.progress(0.0)
            n, hits = 0, 0
            try:
                while cap.isOpened():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    n += 1
                    if n % 2:
                        continue
                    annotated, count, max_conf, _ = detect_ambulances(model, frame, conf_thres)
                    frame_slot.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        use_container_width=True,
                    )
                    if count:
                        hits += 1
                        trigger_emergency_response(
                            annotated, count, max_conf, upv.name, vid_lane
                        )
                    else:
                        tick_traffic_state(cycle_seconds=int(cycle_sec))
                        clear_banner()
                        render_traffic_panel()
                    bar.progress(min(n / total, 1.0))
            finally:
                cap.release()
                if os.path.exists(tfile.name):
                    os.unlink(tfile.name)
            st.success(f"Done. Ambulance detected in {hits} processed frames on {vid_lane} Lane.")

with tab_cam:
    st.subheader("Real-Time Webcam Monitoring")
    st.caption("Uses your local webcam when running Streamlit on your own machine.")
    cam_lane = st.selectbox("Select Camera Lane for Webcam", LANES, index=LANES.index(default_lane), key="cam_lane")
    cam_idx = st.number_input("Camera index", 0, 10, 0)
    run = st.checkbox("Start webcam")
    cam_slot = st.empty()
    if run:
        if model is None:
            st.error("Load `best.pt` weights first to run AI detection.")
        else:
            cap = cv2.VideoCapture(int(cam_idx))
            try:
                while run and cap.isOpened():
                    ok, frame = cap.read()
                    if not ok:
                        st.error("Could not read from camera.")
                        break
                    annotated, count, max_conf, _ = detect_ambulances(model, frame, conf_thres)
                    cam_slot.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        use_container_width=True,
                    )
                    if count:
                        trigger_emergency_response(
                            annotated, count, max_conf, f"webcam_{int(cam_idx)}", cam_lane
                        )
                    else:
                        tick_traffic_state(cycle_seconds=int(cycle_sec))
                        clear_banner()
                        render_traffic_panel()
            finally:
                cap.release()

with tab_sim:
    st.subheader("Smart Traffic Corridor Simulator (Demo Mode)")
    st.write(
        "Test signal preemption, siren beep audio, popup notifications, and incident logging "
        "for any intersection lane without needing a live webcam."
    )
    sim_col1, sim_col2, sim_col3 = st.columns(3)
    with sim_col1:
        sim_lane = st.selectbox("Ambulance Approaching Lane", LANES, index=0, key="sim_lane")
    with sim_col2:
        sim_count = st.number_input("Number of Ambulances", 1, 5, 1, key="sim_count")
    with sim_col3:
        sim_conf = st.slider("Simulated AI Confidence", 0.50, 0.99, 0.92, 0.01, key="sim_conf")

    if st.button("🚨 Simulate Ambulance Detection & Preempt Signal", type="primary"):
        # Build a clean synthetic CCTV snapshot frame for the thumbnail & log
        demo_frame = np.zeros((360, 640, 3), dtype=np.uint8)
        demo_frame[:] = (30, 41, 59)
        cv2.rectangle(demo_frame, (150, 100), (490, 270), (34, 197, 94), 3)
        cv2.putText(
            demo_frame,
            f"AMBULANCE {sim_conf:.2f}",
            (155, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (34, 197, 94),
            2,
        )
        cv2.putText(
            demo_frame,
            f"CAM: {sim_lane.upper()} LANE | GREEN CORRIDOR",
            (40, 325),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (248, 250, 252),
            2,
        )
        trigger_emergency_response(
            demo_frame,
            int(sim_count),
            float(sim_conf),
            "Traffic Simulator",
            sim_lane,
            force_alert=True,
        )
        st.success(
            f"Simulated {sim_count} ambulance(s) on **{sim_lane} Lane**. "
            "Traffic signal overridden to EMERGENCY GREEN and notifications dispatched."
        )

with tab_rep:
    st.subheader("Incident Analytics, Notifications & Printable Reports")
    df_incidents = load_incident_df()
    notifications = load_notifications()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Logged Incidents", len(df_incidents))
    m2.metric(
        "Total Ambulances Cleared",
        int(df_incidents["ambulance_count"].sum()) if not df_incidents.empty else 0,
    )
    m3.metric(
        "Avg Detection Confidence",
        f"{df_incidents['confidence'].mean():.2f}" if not df_incidents.empty else "—",
    )
    m4.metric("Notifications Dispatched", len(notifications))

    if not df_incidents.empty:
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("**Detections by Intersection Lane**")
            lane_counts = df_incidents["lane"].value_counts()
            st.bar_chart(lane_counts)
        with ch2:
            st.markdown("**Detection Confidence Over Incidents**")
            conf_series = df_incidents.iloc[::-1]["confidence"].reset_index(drop=True)
            st.line_chart(conf_series)

        st.markdown("**Persisted Incident & Signal Override Log**")
        st.dataframe(df_incidents, use_container_width=True)
    else:
        st.info("No incidents logged yet. Run a detection or use the Traffic Simulator tab.")

    st.markdown("**Dispatched Notifications Feed (Control Room / Signal Unit / Hospital ER)**")
    if notifications:
        notif_df = pd.DataFrame(notifications[:50])
        st.dataframe(notif_df, use_container_width=True)
    else:
        st.info("No notifications dispatched yet.")

    dl1, dl2 = st.columns(2)
    with dl1:
        csv_bytes = df_incidents.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Incident Log (CSV)",
            data=csv_bytes,
            file_name="ambulance_traffic_report.csv",
            mime="text/csv",
        )
    with dl2:
        html_bytes = build_html_report(df_incidents, notifications).encode("utf-8")
        st.download_button(
            "⬇️ Download Full Report (HTML)",
            data=html_bytes,
            file_name="ambulance_incident_report.html",
            mime="text/html",
        )
