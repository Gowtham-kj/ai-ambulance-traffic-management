# AI-Based Ambulance Traffic Management & Reporting System

A complete mini project built on **YOLOv8 (`best.pt`)** and **Streamlit** that detects ambulances from images, CCTV videos, or live webcams, triggers **emergency siren beep alerts & notifications**, automatically switches a **4-way intersection into Green Corridor mode**, and generates **persistent CSV/HTML incident reports**.

---

## Key Features

1. **YOLOv8 Ambulance Detection (`detector.py`)**
   - Uses your trained `best.pt` model with configurable confidence threshold.
   - Supports **Image**, **Video CCTV**, and **Live Webcam** feeds.
2. **Siren Beep Audio & Notifications (`audio_alert.py`, `app.py`)**
   - In-memory two-tone siren beep (`900 Hz` / `650 Hz` WAV, no external audio file needed).
   - Red emergency corridor banner + Streamlit popup (`st.toast`) notifications + optional live HTTP webhook (`ntfy.sh`, Discord, Slack, or custom JSON endpoint).
3. **Smart 4-Way Traffic Signal Management (`traffic_controller.py`)**
   - Simulates a 4-lane intersection (**North, East, South, West**) with automatic round-robin cycling.
   - On ambulance detection, immediately overrides the assigned lane to **EMERGENCY GREEN CORRIDOR** and locks conflicting cross-lanes to **RED (HOLD)** for a configurable clearance window.
   - Includes an interactive **Traffic Simulator** tab for quick demos without needing a live camera.
4. **Persistent Incident & Notification Reporting (`reporting.py`)**
   - Logs every alert to `reports/incident_log.csv` and notification dispatch records to `reports/notifications.json`.
   - Provides analytics charts (detections by lane, confidence trend) and one-click **CSV** and **HTML** report downloads.

---

## Project Structure

```text
ai-ambulance-traffic-management/
├── app.py                              # Main Streamlit dashboard
├── detector.py                         # YOLOv8 model loading & inference helpers
├── audio_alert.py                      # Two-tone siren beep generator
├── traffic_controller.py               # 4-way smart signal controller & UI cards
├── reporting.py                        # CSV/JSON logging, webhooks & HTML reports
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── notebooks/
│   └── ambulance_yolov8_training.ipynb # YOLOv8 Colab training notebook
└── best.pt                             # Place your trained weights file here
```

---

## Setup & Run

1. **Copy your trained model weights** (`best.pt`) into this folder (`ai-ambulance-traffic-management/best.pt`), or upload `best.pt` directly from the dashboard sidebar when the app opens.
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the Streamlit dashboard**:
   ```bash
   streamlit run app.py
   ```
4. Open the local URL shown in your terminal (usually `http://localhost:8501`).
