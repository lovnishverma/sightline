"""Unit tests for baseline and comparative frame gates."""

import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.vision.baselines import (
    ContinuousGate,
    PeriodicGate,
    NaiveFrameDiffGate,
    ExactDHashGate,
    ThresholdDHashGate,
    GlimpseStyleGate,
    ReductoStyleGate,
    VisualClawStyleGate,
)


def _solid(val):
    return Image.fromarray(np.full((120, 160, 3), val, dtype=np.uint8))


def _gradient():
    x = np.linspace(0, 255, 160, dtype=np.uint8)
    arr = np.tile(x, (120, 1))
    return Image.fromarray(np.stack([arr, arr, arr], axis=-1))


def test_glimpse_respects_one_in_flight():
    g = GlimpseStyleGate(pixel_delta=15, frac_threshold=0.05)
    img0 = _solid(50)
    img1 = _solid(200)
    trig0, _ = g.step(0, 0.0, img0, vlm_busy_until_sec=-1.0)
    assert trig0 is True
    g.on_worker_accept(0, 0.0, img0)
    # While worker is busy until 0.38s, t=0.10s must NOT trigger
    trig_busy, _ = g.step(3, 0.10, img1, vlm_busy_until_sec=0.38)
    assert trig_busy is False
    # Once idle at t=0.40s, dramatic change triggers against last processed img0
    trig_idle, score = g.step(12, 0.40, img1, vlm_busy_until_sec=0.38)
    assert trig_idle is True and score > 0.9


def test_all_gates_smoke():
    img_a = _solid(100)
    img_b = _gradient()
    for gate in [
        ContinuousGate(),
        PeriodicGate(6),
        NaiveFrameDiffGate(0.08),
        ExactDHashGate(),
        ThresholdDHashGate(0.18),
        ReductoStyleGate("edge", 0.05),
        ReductoStyleGate("pixel", 0.10),
        VisualClawStyleGate(h_dedup=6, threshold=0.05),
    ]:
        gate.reset()
        t0, _ = gate.step(0, 0.0, img_a)
        assert t0 is True
        t1, _ = gate.step(1, 0.033, img_a)
        if not isinstance(gate, ContinuousGate):
            assert t1 is False
        t2, _ = gate.step(6, 0.20, img_b)
        assert isinstance(t2, bool)


def test_baselines_adaptive_watchdog_parity():
    """Verify adaptive 60/6 watchdog triggers on stationary streams and matches cached simulator."""
    from scripts.real_feature_cache import extract_frame_features, simulate_baseline_on_cache

    rng = np.random.default_rng(7)
    imgs = []
    feats = []
    for k in range(70):
        val = 100 if k < 65 else 150
        arr = np.full((120, 160, 3), val, dtype=np.uint8)
        if k == 0:
            arr = rng.integers(80, 120, size=(120, 160, 3), dtype=np.uint8)
        imgs.append(Image.fromarray(arr, mode="RGB"))
        feats.append(extract_frame_features(arr))

    cache = {
        "t_sec": np.arange(70, dtype=np.float32) / 30.0,
        "grad_h16": np.stack([f["grad_h16"] for f in feats]),
        "grad_v16": np.stack([f["grad_v16"] for f in feats]),
        "app_hist48": np.stack([f["app_hist48"] for f in feats]),
        "gray32": np.stack([f["gray32"] for f in feats]),
        "g80": np.stack([f["g80"] for f in feats]),
        "canny80_packed": np.stack([f["canny80"] for f in feats]),
        "grad_h8": np.stack([f["grad_h8"] for f in feats]),
        "vc_desc": np.stack([f["vc_desc"] for f in feats]),
    }

    pairs = [
        ("framediff", {"tau": 0.99, "adaptive_watchdog": True}, NaiveFrameDiffGate(0.99, adaptive_watchdog=True)),
        ("thresh_dhash", {"tau": 0.99, "adaptive_watchdog": True}, ThresholdDHashGate(0.99, adaptive_watchdog=True)),
        ("glimpse", {"tau": 0.99, "adaptive_watchdog": True}, GlimpseStyleGate(frac_threshold=0.99, adaptive_watchdog=True)),
        ("reducto", {"feature": "pixel", "tau": 0.99, "adaptive_watchdog": True}, ReductoStyleGate("pixel", 0.99, adaptive_watchdog=True)),
        ("visualclaw", {"tau": 0.99, "h_dedup": 6, "adaptive_watchdog": True}, VisualClawStyleGate(threshold=0.99, h_dedup=6, adaptive_watchdog=True)),
    ]
    for method, params, gate in pairs:
        gate.reset()
        inv_live = []
        busy_until = -1.0
        for idx, (img, ts) in enumerate(zip(imgs, cache["t_sec"])):
            trig, _ = gate.step(idx, float(ts), img, vlm_busy_until_sec=busy_until)
            inv_live.append(trig)
            if trig and method == "glimpse":
                gate.on_worker_accept(idx, float(ts), img)
                busy_until = float(ts) + 0.380
        inv_fast = simulate_baseline_on_cache(cache, method, params, vlm_service_s=0.380)
        assert np.array_equal(np.array(inv_live, dtype=bool), inv_fast), f"Mismatch on {method}+WD"
        # Frame 60 must be forced by T_ambient=60 heartbeat even at tau=0.99
        assert inv_fast[60] is np.True_
