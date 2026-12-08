"""In-memory two-tone siren/beep audio generator for dashboard alerts."""

from __future__ import annotations

import io
import wave

import numpy as np
import streamlit as st


@st.cache_data
def beep_wav(cycles: int = 2) -> bytes:
    """Two-tone siren-like beep generated in memory (no external audio file needed)."""
    sr = 22050
    t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False)
    pattern = [np.sin(2 * np.pi * 900 * t), np.sin(2 * np.pi * 650 * t)] * max(1, cycles)
    tone = np.concatenate(pattern)
    pcm = (tone * 0.6 * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()
