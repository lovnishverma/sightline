"""Measure real AudioQueue preemption latency and offline pyttsx3 TTS synthesis latency."""

import json
import os
import sys
import tempfile
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.speech.audio_manager import AudioQueue
from src.speech.tts import _generate_offline_tts

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_PATH = os.path.join(BASE_DIR, "results", "raw", "audio_preemption_latency.json")


def main():
    # 1. Measure AudioQueue urgent preemption latency under a full 5-item queue
    preempt_ms = []
    for i in range(100):
        q = AudioQueue(max_size=5, urgency_threshold=0.80)
        dummy_paths = []
        for j in range(5):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
                dummy_paths.append(f.name)
            p_amb = AudioQueue.calculate_priority(is_hazard=False, proximity_score=0.2, novelty_score=0.3, urgency_score=0.2)
            q.enqueue(f"ambient msg {j}", dummy_paths[-1], priority=p_amb, is_urgent=False)
        # Dequeue one item so playback is active at low priority
        q.dequeue()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as fu:
            upath = fu.name
        t0 = time.perf_counter()
        p_urg = AudioQueue.calculate_priority(is_hazard=True, proximity_score=0.95, novelty_score=1.0, urgency_score=0.95)
        q.enqueue("Car approaching ahead", upath, priority=p_urg, is_urgent=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        preempt_ms.append(dt_ms)
        q.clear()
        for dp in dummy_paths + [upath]:
            if os.path.exists(dp):
                try:
                    os.unlink(dp)
                except OSError:
                    pass

    # 2. Measure actual offline pyttsx3 (SAPI5) synthesis latency across 10 alerts
    sapi_ms = []
    for phrase in ["Car ahead.", "Stairs ahead.", "Bicycle approaching.", "Person close.", "Curb ahead."] * 2:
        t0 = time.perf_counter()
        p = _generate_offline_tts(phrase)
        dt = (time.perf_counter() - t0) * 1000.0
        if p:
            sapi_ms.append(dt)
            try:
                os.unlink(p)
            except OSError:
                pass

    a_pre = np.asarray(preempt_ms, dtype=np.float64)
    a_sap = np.asarray(sapi_ms, dtype=np.float64)
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Pipeline uses src/speech/tts.py (edge-tts online or pyttsx3 SAPI5 offline), NOT Piper TTS or 30ms earcon.",
        "audio_queue_preemption_ms": {
            "n_trials": len(preempt_ms),
            "mean_ms": round(float(a_pre.mean()), 4),
            "sd_ms": round(float(a_pre.std(ddof=1)), 4),
            "p95_ms": round(float(np.percentile(a_pre, 95)), 4),
            "max_ms": round(float(a_pre.max()), 4),
        },
        "offline_pyttsx3_synthesis_ms": {
            "n_trials": len(sapi_ms),
            "mean_ms": round(float(a_sap.mean()), 2) if len(sapi_ms) else None,
            "sd_ms": round(float(a_sap.std(ddof=1)), 2) if len(sapi_ms) > 1 else None,
            "p95_ms": round(float(np.percentile(a_sap, 95)), 2) if len(sapi_ms) else None,
        },
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
