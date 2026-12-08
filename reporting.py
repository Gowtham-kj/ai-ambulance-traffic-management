"""Persistent incident logging, notification dispatch, and report generation."""

from __future__ import annotations

import csv
import html
import json
import os
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any

import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
INCIDENT_CSV = os.path.join(REPORTS_DIR, "incident_log.csv")
NOTIFICATIONS_JSON = os.path.join(REPORTS_DIR, "notifications.json")

CSV_FIELDS = [
    "incident_id",
    "timestamp",
    "lane",
    "source",
    "ambulance_count",
    "confidence",
    "signal_action",
    "notification_status",
]


def _ensure_reports_dir() -> None:
    os.makedirs(REPORTS_DIR, exist_ok=True)


def load_incident_df() -> pd.DataFrame:
    """Load persisted incidents from CSV as a DataFrame (newest first)."""
    _ensure_reports_dir()
    if not os.path.exists(INCIDENT_CSV):
        return pd.DataFrame(columns=CSV_FIELDS)
    try:
        df = pd.read_csv(INCIDENT_CSV)
        if df.empty:
            return pd.DataFrame(columns=CSV_FIELDS)
        return df.iloc[::-1].reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=CSV_FIELDS)


def load_notifications() -> list[dict[str, Any]]:
    """Load persisted notification dispatch records (newest first)."""
    _ensure_reports_dir()
    if not os.path.exists(NOTIFICATIONS_JSON):
        return []
    try:
        with open(NOTIFICATIONS_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_notifications(items: list[dict[str, Any]]) -> None:
    _ensure_reports_dir()
    with open(NOTIFICATIONS_JSON, "w", encoding="utf-8") as f:
        json.dump(items[:200], f, indent=2)


def _send_webhook(webhook_url: str, payload: dict[str, Any]) -> str:
    """Send an optional HTTP JSON webhook notification (e.g., ntfy/Discord/custom)."""
    if not webhook_url.strip():
        return "Simulated (Local Dashboard)"
    try:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            webhook_url.strip(),
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            return f"Webhook Delivered ({resp.status})"
    except urllib.error.URLError as exc:
        return f"Webhook Failed ({exc.reason})"
    except Exception as exc:
        return f"Webhook Error ({exc})"


def record_incident_and_notify(
    lane: str,
    source: str,
    count: int,
    conf: float,
    signal_action: str,
    webhook_url: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Persist an ambulance detection incident and dispatch notifications."""
    _ensure_reports_dir()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    incident_id = f"AMB-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    message = (
        f"EMERGENCY PRIORITY: {count} ambulance(s) detected on {lane} Lane "
        f"(confidence {conf:.2f}, source: {source}). Action: {signal_action}"
    )

    webhook_status = _send_webhook(
        webhook_url,
        {
            "incident_id": incident_id,
            "timestamp": now_str,
            "lane": lane,
            "source": source,
            "ambulance_count": count,
            "confidence": round(conf, 4),
            "signal_action": signal_action,
            "message": message,
        },
    )

    row = {
        "incident_id": incident_id,
        "timestamp": now_str,
        "lane": lane,
        "source": source,
        "ambulance_count": int(count),
        "confidence": round(float(conf), 4),
        "signal_action": signal_action,
        "notification_status": webhook_status,
    }

    write_header = not os.path.exists(INCIDENT_CSV)
    with open(INCIDENT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    new_notifications = [
        {
            "incident_id": incident_id,
            "timestamp": now_str,
            "recipient": "Traffic Control Room",
            "channel": "Dashboard + Siren Alert",
            "lane": lane,
            "message": message,
            "status": "Delivered",
        },
        {
            "incident_id": incident_id,
            "timestamp": now_str,
            "recipient": f"{lane} Junction Signal Unit",
            "channel": "Signal Preemption Controller",
            "lane": lane,
            "message": f"Switch {lane} Lane to EMERGENCY GREEN; hold cross-lanes RED.",
            "status": "Executed",
        },
        {
            "incident_id": incident_id,
            "timestamp": now_str,
            "recipient": "Hospital ER & Dispatch",
            "channel": "External Webhook" if webhook_url.strip() else "Simulated SMS/Push",
            "lane": lane,
            "message": f"Incoming ambulance cleared via {lane} Lane corridor.",
            "status": webhook_status,
        },
    ]

    existing = load_notifications()
    updated = new_notifications + existing
    _save_notifications(updated)
    return row, new_notifications


def clear_persisted_reports() -> None:
    """Clear persisted CSV and JSON report logs."""
    _ensure_reports_dir()
    for path in (INCIDENT_CSV, NOTIFICATIONS_JSON):
        if os.path.exists(path):
            os.remove(path)


def build_html_report(df: pd.DataFrame, notifications: list[dict[str, Any]]) -> str:
    """Generate a formatted HTML summary report ready for download or printing."""
    total_incidents = len(df)
    total_ambulances = int(df["ambulance_count"].sum()) if not df.empty else 0
    avg_conf = f"{df['confidence'].mean():.2f}" if not df.empty else "0.00"
    top_lane = df["lane"].mode().iloc[0] if not df.empty else "—"
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rows_html = ""
    for _, r in df.head(100).iterrows():
        rows_html += (
            "<tr>"
            f"<td>{html.escape(str(r['incident_id']))}</td>"
            f"<td>{html.escape(str(r['timestamp']))}</td>"
            f"<td>{html.escape(str(r['lane']))}</td>"
            f"<td>{html.escape(str(r['source']))}</td>"
            f"<td>{html.escape(str(r['ambulance_count']))}</td>"
            f"<td>{html.escape(str(r['confidence']))}</td>"
            f"<td>{html.escape(str(r['signal_action']))}</td>"
            f"<td>{html.escape(str(r['notification_status']))}</td>"
            "</tr>"
        )
    if not rows_html:
        rows_html = '<tr><td colspan="8" style="text-align:center;">No incidents recorded yet.</td></tr>'

    notif_html = ""
    for n in notifications[:30]:
        notif_html += (
            "<tr>"
            f"<td>{html.escape(str(n.get('timestamp', '')))}</td>"
            f"<td>{html.escape(str(n.get('recipient', '')))}</td>"
            f"<td>{html.escape(str(n.get('channel', '')))}</td>"
            f"<td>{html.escape(str(n.get('message', '')))}</td>"
            f"<td>{html.escape(str(n.get('status', '')))}</td>"
            "</tr>"
        )
    if not notif_html:
        notif_html = '<tr><td colspan="5" style="text-align:center;">No notifications logged yet.</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>AI Ambulance Traffic Management Report</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 28px; color: #0f172a; }}
    h1 {{ color: #b91c1c; margin-bottom: 4px; }}
    .meta {{ color: #475569; margin-bottom: 20px; }}
    .kpis {{ display: flex; gap: 14px; margin-bottom: 24px; flex-wrap: wrap; }}
    .kpi {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 18px; min-width: 150px; }}
    .kpi .label {{ font-size: 12px; color: #64748b; }}
    .kpi .val {{ font-size: 22px; font-weight: 700; color: #0f172a; }}
    table {{ width: 100%; border-collapse: collapse; margin-bottom: 28px; font-size: 13px; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 8px; text-align: left; }}
    th {{ background: #1e293b; color: #ffffff; }}
    tr:nth-child(even) {{ background: #f8fafc; }}
  </style>
</head>
<body>
  <h1>AI-Based Ambulance Traffic Management &amp; Reporting</h1>
  <div class="meta">Generated on {generated_at}</div>
  <div class="kpis">
    <div class="kpi"><div class="label">Total Incidents</div><div class="val">{total_incidents}</div></div>
    <div class="kpi"><div class="label">Ambulances Detected</div><div class="val">{total_ambulances}</div></div>
    <div class="kpi"><div class="label">Average Confidence</div><div class="val">{avg_conf}</div></div>
    <div class="kpi"><div class="label">Peak Priority Lane</div><div class="val">{html.escape(str(top_lane))}</div></div>
  </div>
  <h2>Incident &amp; Signal Preemption Log</h2>
  <table>
    <thead>
      <tr>
        <th>Incident ID</th><th>Timestamp</th><th>Lane</th><th>Source</th>
        <th>Count</th><th>Confidence</th><th>Signal Action</th><th>Notification</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
  <h2>Dispatched Notifications</h2>
  <table>
    <thead>
      <tr><th>Timestamp</th><th>Recipient</th><th>Channel</th><th>Message</th><th>Status</th></tr>
    </thead>
    <tbody>{notif_html}</tbody>
  </table>
</body>
</html>
"""
