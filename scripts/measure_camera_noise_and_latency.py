"""
Step 3 Hardware Measurement 1:
  - Captures real consecutive frames from attached host camera (cv2.VideoCapture(0)).
  - Measures true per-stage camera-to-gate latency (capture, resize, PrioritySceneGate).
  - Measures empirical differential pixel noise sigma_diff on static stationary frames
    and sweeps dead-zone eps in [0..15] to evaluate noise flip rejection vs. k*sigma_diff.

Outputs:
  results/raw/camera_noise_and_latency.json
"""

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
OUT_PATH = os.path.join(BASE_DIR, "results", "raw", "camera_noise_and_latency.json")


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No camera device available at index 0.")

    # Warm up camera AE/AWB for 30 frames
    for _ in range(30):
        cap.read()

    n_frames = 300
    t_cap_ms, t_res_ms, t_gate_ms, t_tot_ms = [], [], [], []
    frames_17x16 = []
    frames_16x17 = []
    frames_rgb = []

    gate = PrioritySceneGate(
        alpha=0.25, beta=0.20, gamma=0.30, delta=0.25, threshold=0.18,
        heartbeat_interval=60, cooldown_interval=6, eps=7.0,
        adaptive_watchdog=True, t_ambient=60, t_active=6,
        use_2d_hash=True, use_roi_motion=True, roi_grid=4,
    )

    print(f"Capturing {n_frames} live frames from camera index 0...", flush=True)
    for _ in range(n_frames):
        t0 = time.perf_counter()
        ret, frame_bgr = cap.read()
        t1 = time.perf_counter()
        if not ret:
            continue
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        prev = Image.fromarray(cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA), mode="RGB")
        t2 = time.perf_counter()
        gate.evaluate_change(prev)
        t3 = time.perf_counter()

        t_cap_ms.append((t1 - t0) * 1000.0)
        t_res_ms.append((t2 - t1) * 1000.0)
        t_gate_ms.append((t3 - t2) * 1000.0)
        t_tot_ms.append((t3 - t0) * 1000.0)

        gray_f = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        frames_rgb.append(gray_f)
        frames_17x16.append(np.array(prev.resize((17, 16), Image.Resampling.LANCZOS).convert("L"), dtype=np.float32))
        frames_16x17.append(np.array(prev.resize((16, 17), Image.Resampling.LANCZOS).convert("L"), dtype=np.float32))

    cap.release()
    native_h, native_w = frames_rgb[0].shape

    # Temporal per-pixel noise across consecutive frames (capture held steady)
    stack_gray = np.stack(frames_rgb)  # (N, H, W)
    temporal_diff = np.diff(stack_gray, axis=0)  # I_t - I_{t-1}
    sigma_temporal_diff = float(np.std(temporal_diff))
    sigma_per_pixel_est = float(sigma_temporal_diff / np.sqrt(2.0))

    # Downsampled 17x16 adjacent spatial gradient difference noise
    h_grads = np.stack([f[:, :-1] - f[:, 1:] for f in frames_17x16])  # (N, 16, 16)
    v_grads = np.stack([f[:-1, :] - f[1:, :] for f in frames_16x17])  # (N, 16, 16)
    grad_temporal_delta_h = np.diff(h_grads, axis=0)
    sigma_dhash_grad_diff = float(np.std(grad_temporal_delta_h))

    # Flat-region subset: pixels in lowest 25% spatial gradient magnitude (|Delta_x| <= 2 DN in mean frame)
    mean_h_grad = np.mean(h_grads, axis=0)
    flat_mask = np.abs(mean_h_grad) <= 2.0
    if np.any(flat_mask):
        flat_vals = h_grads[:, flat_mask]
        sigma_flat_grad = float(np.std(flat_vals))
    else:
        sigma_flat_grad = float(np.std(grad_temporal_delta_h))

    # Sweep eps on bit flip rate vs frame 0 across stationary capture
    eps_sweep = []
    for eps in [0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 12.0, 15.0]:
        bh = (h_grads > eps) if eps > 0.0 else (h_grads > 0.0)
        bv = (v_grads > eps) if eps > 0.0 else (v_grads > 0.0)
        bits2d = np.concatenate([bh.reshape(len(bh), -1), bv.reshape(len(bv), -1)], axis=1)
        ref = bits2d[0]
        ham = np.mean(bits2d[1:] != ref, axis=1)
        # Frames triggering exact-bit-change (any flip) vs tau=0.18
        any_flip_pct = float(np.mean(ham > 0.0) * 100.0)
        mean_ham = float(np.mean(ham))
        max_ham = float(np.max(ham))
        eps_sweep.append({
            "eps_dn": eps,
            "any_bit_flip_frames_pct": round(any_flip_pct, 2),
            "mean_hamming_dist": round(mean_ham, 5),
            "max_hamming_dist": round(max_ham, 5),
            "eps_over_sigma_diff_temporal": round(eps / sigma_temporal_diff, 2) if sigma_temporal_diff > 0 else None,
            "eps_over_sigma_dhash_flat": round(eps / sigma_flat_grad, 2) if sigma_flat_grad > 0 else None,
        })

    def _stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(a)), 3),
            "std_ms": round(float(np.std(a, ddof=1)), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "max_ms": round(float(np.max(a)), 3),
        }

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device_note": "Host Windows laptop webcam (index 0); NOT Jetson CSI/ISP hardware.",
        "resolution": [int(native_w), int(native_h)],
        "frames_measured": len(t_tot_ms),
        "latency_breakdown": {
            "capture_ms": _stats(t_cap_ms),
            "cvt_and_resize_to_160x120_ms": _stats(t_res_ms),
            "gate_evaluate_ms": _stats(t_gate_ms),
            "end_to_end_cam_to_gate_ms": _stats(t_tot_ms),
        },
        "noise_calibration": {
            "sigma_temporal_diff_dn": round(sigma_temporal_diff, 4),
            "sigma_sensor_est_dn": round(sigma_per_pixel_est, 4),
            "sigma_dhash_grad_diff_dn": round(sigma_dhash_grad_diff, 4),
            "sigma_dhash_flat_region_dn": round(sigma_flat_grad, 4),
            "flat_region_cells": int(np.sum(flat_mask)),
            "eps_sweep": eps_sweep,
        },
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved camera hardware telemetry -> {OUT_PATH}")
    print("Latency E2E cam->gate mean:", out["latency_breakdown"]["end_to_end_cam_to_gate_ms"])
    print("Noise calibration:", {k: v for k, v in out["noise_calibration"].items() if k != "eps_sweep"})


if __name__ == "__main__":
    main()
