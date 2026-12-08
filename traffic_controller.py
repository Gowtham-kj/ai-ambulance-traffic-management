"""Smart 4-way intersection traffic signal controller with emergency preemption."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import streamlit as st


LANES = ["North", "East", "South", "West"]
JUNCTION_NAME = "MG Road – Central Hospital Junction"


def init_traffic_state() -> dict[str, Any]:
    """Initialize traffic controller state in Streamlit session_state."""
    if "traffic_state" not in st.session_state:
        now = time.time()
        st.session_state["traffic_state"] = {
            "junction": JUNCTION_NAME,
            "mode": "NORMAL",
            "active_index": 0,
            "active_lane": LANES[0],
            "emergency_lane": None,
            "emergency_until": 0.0,
            "last_switch": now,
            "cycle_seconds": 12,
            "clearance_seconds": 15,
            "override_count": 0,
            "last_action": "Normal round-robin signal cycle active.",
            "last_updated": datetime.now().strftime("%H:%M:%S"),
        }
    return st.session_state["traffic_state"]


def trigger_emergency_corridor(
    lane: str,
    clearance_seconds: int = 15,
    count: int = 1,
    conf: float = 0.0,
) -> tuple[dict[str, Any], bool]:
    """Preempt normal traffic cycle to open a green corridor on `lane`.

    Returns:
        (updated_state, is_new_override)
    """
    state = init_traffic_state()
    if lane not in LANES:
        lane = LANES[0]

    now = time.time()
    is_new_override = (
        state["mode"] != "EMERGENCY" or state["emergency_lane"] != lane
    )

    state["mode"] = "EMERGENCY"
    state["emergency_lane"] = lane
    state["active_lane"] = lane
    state["active_index"] = LANES.index(lane)
    state["clearance_seconds"] = int(clearance_seconds)
    state["emergency_until"] = now + int(clearance_seconds)
    if is_new_override:
        state["override_count"] += 1
    state["last_action"] = (
        f"GREEN CORRIDOR ACTIVE on {lane} Lane "
        f"({count} ambulance(s), conf {conf:.2f}) — Cross-lanes locked RED."
    )
    state["last_updated"] = datetime.now().strftime("%H:%M:%S")
    return state, is_new_override


def clear_emergency_corridor() -> dict[str, Any]:
    """Return the intersection to normal automated signal cycling."""
    state = init_traffic_state()
    if state["mode"] == "EMERGENCY":
        prev_lane = state["emergency_lane"]
        state["mode"] = "NORMAL"
        state["emergency_lane"] = None
        state["emergency_until"] = 0.0
        state["last_switch"] = time.time()
        state["last_action"] = (
            f"Emergency corridor on {prev_lane} cleared — Resuming normal cycle."
        )
        state["last_updated"] = datetime.now().strftime("%H:%M:%S")
    return state


def step_normal_cycle() -> dict[str, Any]:
    """Manually advance to the next lane in normal mode."""
    state = init_traffic_state()
    state["mode"] = "NORMAL"
    state["emergency_lane"] = None
    state["emergency_until"] = 0.0
    state["active_index"] = (state["active_index"] + 1) % len(LANES)
    state["active_lane"] = LANES[state["active_index"]]
    state["last_switch"] = time.time()
    state["last_action"] = f"Normal cycle switched GREEN to {state['active_lane']} Lane."
    state["last_updated"] = datetime.now().strftime("%H:%M:%S")
    return state


def tick_traffic_state(cycle_seconds: int | None = None) -> dict[str, Any]:
    """Advance timers for emergency clearance or normal round-robin cycling."""
    state = init_traffic_state()
    if cycle_seconds is not None:
        state["cycle_seconds"] = int(cycle_seconds)

    now = time.time()
    if state["mode"] == "EMERGENCY":
        if now >= state["emergency_until"]:
            clear_emergency_corridor()
        return state

    elapsed = now - state["last_switch"]
    if elapsed >= state["cycle_seconds"]:
        state["active_index"] = (state["active_index"] + 1) % len(LANES)
        state["active_lane"] = LANES[state["active_index"]]
        state["last_switch"] = now
        state["last_action"] = f"Normal cycle switched GREEN to {state['active_lane']} Lane."
        state["last_updated"] = datetime.now().strftime("%H:%M:%S")
    return state


def get_lane_signal(state: dict[str, Any], lane: str) -> tuple[str, int]:
    """Return (light_state, remaining_seconds) for a given lane."""
    now = time.time()
    if state["mode"] == "EMERGENCY":
        rem = max(0, int(round(state["emergency_until"] - now)))
        if lane == state["emergency_lane"]:
            return "EMERGENCY GREEN", rem
        return "RED (HOLD)", rem

    elapsed = now - state["last_switch"]
    rem = max(0, int(round(state["cycle_seconds"] - elapsed)))
    if lane == state["active_lane"]:
        if rem <= 2:
            return "YELLOW", rem
        return "GREEN", rem
    return "RED", rem


def render_intersection_html(state: dict[str, Any]) -> str:
    """Build an HTML card grid visualizing all 4 traffic signals."""
    cards: list[str] = []
    for lane in LANES:
        light, rem = get_lane_signal(state, lane)
        if light == "EMERGENCY GREEN":
            border = "#16a34a"
            bg = "#052e16"
            badge_bg = "#dc2626"
            badge_txt = "🚑 EMERGENCY GREEN CORRIDOR"
            red_op, yel_op, grn_op = "0.2", "0.2", "1.0"
        elif light == "GREEN":
            border = "#22c55e"
            bg = "#0f172a"
            badge_bg = "#16a34a"
            badge_txt = "● GREEN"
            red_op, yel_op, grn_op = "0.2", "0.2", "1.0"
        elif light == "YELLOW":
            border = "#eab308"
            bg = "#0f172a"
            badge_bg = "#ca8a04"
            badge_txt = "● YELLOW (CLEARING)"
            red_op, yel_op, grn_op = "0.2", "1.0", "0.2"
        else:
            border = "#ef4444"
            bg = "#0f172a"
            badge_bg = "#991b1b"
            badge_txt = f"● {light}"
            red_op, yel_op, grn_op = "1.0", "0.2", "0.2"

        card_html = (
            f'<div style="flex:1;min-width:170px;background:{bg};border:2px solid {border};'
            'border-radius:12px;padding:14px;color:#f8fafc;text-align:center;">'
            f'<div style="font-size:15px;font-weight:700;margin-bottom:8px;">{lane} Lane</div>'
            '<div style="display:inline-flex;gap:8px;background:#020617;padding:8px 12px;'
            'border-radius:999px;margin-bottom:10px;border:1px solid #334155;">'
            f'<span style="width:16px;height:16px;border-radius:50%;background:#ef4444;opacity:{red_op};display:inline-block;"></span>'
            f'<span style="width:16px;height:16px;border-radius:50%;background:#facc15;opacity:{yel_op};display:inline-block;"></span>'
            f'<span style="width:16px;height:16px;border-radius:50%;background:#22c55e;opacity:{grn_op};display:inline-block;"></span>'
            '</div>'
            f'<div style="background:{badge_bg};color:#ffffff;font-size:12px;font-weight:700;'
            f'padding:5px 8px;border-radius:6px;margin-bottom:6px;">{badge_txt}</div>'
            f'<div style="font-size:12px;color:#cbd5e1;">Timer: <b>{rem}s</b></div>'
            '</div>'
        )
        cards.append(card_html)

    return (
        '<div style="display:flex;flex-wrap:wrap;gap:12px;margin:8px 0 14px 0;">'
        + "".join(cards)
        + "</div>"
    )
