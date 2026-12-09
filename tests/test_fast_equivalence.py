"""Verify bit-exact parity between PrioritySceneGate and simulate_sightline_on_cache."""

import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.vision.priority_gate import PrioritySceneGate
from scripts.real_feature_cache import extract_frame_features, simulate_sightline_on_cache


def test_fast_simulator_matches_priority_gate_exactly():
    rng = np.random.default_rng(123)
    frames = []
    feats_list = []
    labels = []
    for t in range(40):
        arr = np.full((120, 160, 3), 120, dtype=np.uint8)
        if t in (8, 9, 10, 22, 23, 24):
            arr[20:70, 30:90] = [230, 30, 30]
            labels.append(["car"])
        else:
            labels.append([])
        arr = np.clip(arr.astype(np.float32) + rng.normal(0, 3.0, arr.shape), 0, 255).astype(np.uint8)
        frames.append(Image.fromarray(arr, mode="RGB"))
        feats_list.append(extract_frame_features(arr))

    cache = {
        "grad_h16": np.stack([f["grad_h16"] for f in feats_list]),
        "grad_v16": np.stack([f["grad_v16"] for f in feats_list]),
        "app_hist48": np.stack([f["app_hist48"] for f in feats_list]),
        "gray32": np.stack([f["gray32"] for f in feats_list]),
    }

    for use_2d, use_roi, eps in [(False, False, 0.0), (True, True, 7.0)]:
        gate = PrioritySceneGate(
            alpha=0.25, beta=0.20, gamma=0.30, delta=0.25,
            threshold=0.18, heartbeat_interval=15, cooldown_interval=6,
            eps=eps, adaptive_watchdog=True, t_ambient=15, t_active=6,
            use_2d_hash=use_2d, use_roi_motion=use_roi, roi_grid=4,
        )
        direct_inv = []
        for img, lbl in zip(frames, labels):
            trig, _, _ = gate.evaluate_change(img, detection_labels=lbl)
            direct_inv.append(trig)

        oracle = np.array(["car" in l for l in labels], dtype=bool)
        fast_inv, _ = simulate_sightline_on_cache(
            cache,
            alpha=0.25, beta=0.20, gamma=0.30, delta=0.25,
            threshold=0.18, heartbeat_interval=15, cooldown_interval=6,
            eps=eps, adaptive_watchdog=True, t_ambient=15, t_active=6,
            use_2d_hash=use_2d, use_roi_motion=use_roi, roi_grid=4,
            hazard_oracle_per_frame=oracle,
        )
        # Note: grad_h16 uses float16 so verify exact agreement on non-boundary synthetic sequences
        assert np.array_equal(np.array(direct_inv), fast_inv), f"Mismatch for 2d={use_2d}, roi={use_roi}"
