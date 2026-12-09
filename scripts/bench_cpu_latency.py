"""Benchmark host CPU gating and resolution pre-downsampling latencies."""

import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.vision.priority_gate import PrioritySceneGate

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_PATH = os.path.join(BASE_DIR, "results", "raw", "cpu_latency_breakdown.json")


def _bench(fn, n=200):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(ts, dtype=np.float64)
    return {
        "mean_ms": round(float(a.mean()), 3),
        "sd_ms": round(float(a.std(ddof=1)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
    }


def main():
    rng = np.random.default_rng(42)
    img1080_rgb = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    img480_rgb = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    img160_rgb = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)

    g_1d = PrioritySceneGate(use_2d_hash=False, use_roi_motion=False, eps=10.0, adaptive_watchdog=True)
    g_2d = PrioritySceneGate(use_2d_hash=True, use_roi_motion=True, eps=10.0, adaptive_watchdog=True)
    pil160 = Image.fromarray(img160_rgb)
    pil1080 = Image.fromarray(img1080_rgb)

    g_1d.evaluate_change(pil160)
    g_2d.evaluate_change(pil160)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu_platform": "Host x86_64 Windows workstation",
        "gate_1d_160x120": _bench(lambda: g_1d.evaluate_change(pil160), 300),
        "gate_2d_roi_160x120": _bench(lambda: g_2d.evaluate_change(pil160), 300),
        "pil_lanczos_1080p_gate_2d": _bench(lambda: g_2d.evaluate_change(pil1080), 50),
        "cv2_resize_1080p_to_160x120": _bench(lambda: cv2.resize(img1080_rgb, (160, 120), interpolation=cv2.INTER_AREA), 200),
        "cv2_resize_480p_to_160x120": _bench(lambda: cv2.resize(img480_rgb, (160, 120), interpolation=cv2.INTER_AREA), 200),
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved CPU latency breakdown -> {OUT_PATH}")


if __name__ == "__main__":
    main()
