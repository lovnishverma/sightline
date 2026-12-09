"""
Fast, bit-exact feature extraction & simulator helpers for real-video SightLine experiments.

Extracts per-frame representations ONCE from decoded 160x120 RGB preview frames so that
hundreds of gating thresholds, dead-zones (eps), ROI grids, and comparative baselines
can be swept deterministically across tuning and held-out test splits.

Bit-exactness against PrioritySceneGate.evaluate_change() is verified in tests/test_fast_equivalence.py.
"""

import os
import sys
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def extract_frame_features(rgb_160x120: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Compute exact per-frame raw signals from a 160x120 uint8 RGB preview frame.
    Note: storing raw gradient differences (grad_h16, grad_v16) allows exact bit
    generation for ANY dead-zone threshold eps >= 0 without re-decoding video.
    """
    pil_img = Image.fromarray(rgb_160x120, mode="RGB")

    # 1. Exact PrioritySceneGate horizontal and vertical difference arrays (S=16)
    gray_h = np.array(pil_img.resize((17, 16), Image.Resampling.LANCZOS).convert("L"), dtype=np.float32)
    grad_h16 = (gray_h[:, :-1] - gray_h[:, 1:]).flatten()  # (256,)

    gray_v = np.array(pil_img.resize((16, 17), Image.Resampling.LANCZOS).convert("L"), dtype=np.float32)
    grad_v16 = (gray_v[:-1, :] - gray_v[1:, :]).flatten()  # (256,)

    # 2. Exact PrioritySceneGate 48-bin RGB appearance proxy (L2-normalized) via fast bitshift bincount
    r_hist = np.bincount((rgb_160x120[:, :, 0] >> 4).ravel(), minlength=16).astype(np.float64)
    g_hist = np.bincount((rgb_160x120[:, :, 1] >> 4).ravel(), minlength=16).astype(np.float64)
    b_hist = np.bincount((rgb_160x120[:, :, 2] >> 4).ravel(), minlength=16).astype(np.float64)
    # density=True scales by 1 / (N * bin_width), which cancels in L2 normalization, but preserve exact order
    scale = 1.0 / (float(rgb_160x120.shape[0] * rgb_160x120.shape[1]) * 16.0)
    app_hist48 = np.concatenate([r_hist * scale, g_hist * scale, b_hist * scale]).astype(np.float32)
    app_hist48 = app_hist48 / (np.linalg.norm(app_hist48) + 1e-7)

    # 3. Exact PrioritySceneGate 32x32 bilinear grayscale thumbnail
    gray32 = np.array(pil_img.resize((32, 32), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)

    # 4. Glimpse / Reducto 80x60 grayscale & Canny edge map
    g80 = cv2.resize(cv2.cvtColor(rgb_160x120, cv2.COLOR_RGB2GRAY), (80, 60), interpolation=cv2.INTER_AREA)
    canny80 = (cv2.Canny(g80, 80, 160) > 0).astype(np.uint8)

    # 5. VisualClaw 64-bit dHash gradients (9x8) + lightweight HSV+edge+luma descriptor
    g9x8 = cv2.resize(g80, (9, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    grad_h8 = (g9x8[:, :-1] - g9x8[:, 1:]).flatten()  # (64,)

    hsv = cv2.cvtColor(rgb_160x120, cv2.COLOR_RGB2HSV)
    hh = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hs = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    hv = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
    vhist = np.concatenate([hh, hs, hv]).astype(np.float32)
    vhist /= (np.linalg.norm(vhist) + 1e-7)
    edge_density = float(np.mean(canny80))
    luma = float(np.mean(g80) / 255.0)
    vc_desc = np.concatenate([vhist * 0.85, np.array([edge_density * 0.4, luma * 0.3], dtype=np.float32)])
    vc_desc /= (np.linalg.norm(vc_desc) + 1e-7)

    return {
        "grad_h16": grad_h16.astype(np.float16),
        "grad_v16": grad_v16.astype(np.float16),
        "app_hist48": app_hist48.astype(np.float32),
        "gray32": gray32.astype(np.uint8),
        "g80": g80.astype(np.uint8),
        "canny80": np.packbits(canny80.flatten()),
        "grad_h8": grad_h8.astype(np.float16),
        "vc_desc": vc_desc.astype(np.float32),
    }


def extract_clip_features(video_path: str, max_fps: float = 30.0) -> Dict[str, np.ndarray]:
    """Decode video once, downsample >max_fps deterministically, resize to 160x120 preview."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    stride = max(1, int(round(native_fps / max_fps))) if native_fps > max_fps + 0.5 else 1

    gh16_list, gv16_list, app_list, g32_list = [], [], [], []
    g80_list, canny_list, gh8_list, vc_list, t_sec_list, raw_idx_list = [], [], [], [], [], []

    raw_idx = 0
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if raw_idx % stride == 0:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            prev160 = cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
            feats = extract_frame_features(prev160)
            gh16_list.append(feats["grad_h16"])
            gv16_list.append(feats["grad_v16"])
            app_list.append(feats["app_hist48"])
            g32_list.append(feats["gray32"])
            g80_list.append(feats["g80"])
            canny_list.append(feats["canny80"])
            gh8_list.append(feats["grad_h8"])
            vc_list.append(feats["vc_desc"])
            t_sec_list.append(raw_idx / native_fps)
            raw_idx_list.append(raw_idx)
        raw_idx += 1
    cap.release()

    return {
        "native_fps": np.array([native_fps], dtype=np.float32),
        "stride": np.array([stride], dtype=np.int32),
        "t_sec": np.array(t_sec_list, dtype=np.float32),
        "raw_idx": np.array(raw_idx_list, dtype=np.int32),
        "grad_h16": np.stack(gh16_list),
        "grad_v16": np.stack(gv16_list),
        "app_hist48": np.stack(app_list),
        "gray32": np.stack(g32_list),
        "g80": np.stack(g80_list),
        "canny80_packed": np.stack(canny_list),
        "grad_h8": np.stack(gh8_list),
        "vc_desc": np.stack(vc_list),
    }


def simulate_sightline_on_cache(
    cache: Dict[str, np.ndarray],
    alpha: float = 0.25,
    beta: float = 0.20,
    gamma: float = 0.30,
    delta: float = 0.25,
    threshold: float = 0.18,
    heartbeat_interval: Optional[int] = 60,
    cooldown_interval: int = 6,
    eps: float = 7.0,
    theta_override: float = 0.02,
    theta_active: float = 0.02,
    t_ambient: Optional[int] = 60,
    t_active: int = 6,
    adaptive_watchdog: bool = False,
    use_2d_hash: bool = False,
    use_roi_motion: bool = False,
    roi_weight: float = 0.50,
    theta_roi: float = 0.08,
    roi_grid: int = 4,
    hazard_oracle_per_frame: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Bit-equivalent vectorized simulation of PrioritySceneGate over cached clip features.
    Note: when hazard_oracle_per_frame is None (realistic deployment w/o VLM oracle, or
    before detection integration), cached_hazard stays 0.0 unless a hazard label feeds back.
    When evaluating hazard persistence sensitivity, hazard_oracle_per_frame passes the
    clip's active hazard mask only ON invoked frames (causal update).
    """
    tot = alpha + beta + gamma + delta
    a, b, g_w, d = alpha / tot, beta / tot, gamma / tot, delta / tot

    gh = cache["grad_h16"].astype(np.float32)
    gv = cache["grad_v16"].astype(np.float32)
    app = cache["app_hist48"].astype(np.float32)
    g32 = cache["gray32"].astype(np.float32)

    bits_h = (gh > eps) if eps > 0.0 else (gh > 0.0)
    if use_2d_hash:
        bits_v = (gv > eps) if eps > 0.0 else (gv > 0.0)
        hashes = np.concatenate([bits_h, bits_v], axis=1)
    else:
        hashes = bits_h

    n = len(hashes)
    invocations = np.zeros(n, dtype=bool)
    bs = 32 // roi_grid

    prev_hash = None
    prev_emb = None
    prev_gray = None
    cached_hazard = 0.0
    frames_since_inv = 0
    frames_since_alert = float("inf")
    cur_hb = heartbeat_interval

    for t in range(n):
        ch = hashes[t]
        ce = app[t]
        cg = g32[t]
        if prev_hash is None:
            prev_hash, prev_emb, prev_gray = ch, ce, cg
            frames_since_inv = 0
            if hazard_oracle_per_frame is not None and hazard_oracle_per_frame[t]:
                cached_hazard = 1.0
                frames_since_alert = 0
            invocations[t] = True
            continue

        s_vis = float(np.mean(ch != prev_hash))
        cos_sim = float(np.dot(ce, prev_emb))
        s_app = 0.0 if (cos_sim >= 0.99999 or np.array_equal(ce, prev_emb)) else float(np.clip(1.0 - cos_sim, 0.0, 1.0))

        diff = np.abs(cg - prev_gray) / 255.0
        s_mot_global = float(np.mean(diff))
        if use_roi_motion:
            s_roi_max = float(diff.reshape(roi_grid, bs, roi_grid, bs).mean(axis=(1, 3)).max())
            s_mot = float((1.0 - roi_weight) * s_mot_global + roi_weight * s_roi_max)
        else:
            s_roi_max = float(diff.reshape(roi_grid, bs, roi_grid, bs).mean(axis=(1, 3)).max())
            s_mot = s_mot_global

        motion_active = (s_mot >= theta_active) or (use_roi_motion and s_roi_max >= theta_roi)
        if adaptive_watchdog:
            cur_hb = t_active if (motion_active or cached_hazard > 0) else t_ambient

        frames_since_alert += 1
        motion_override = (s_mot >= theta_override) or (use_roi_motion and s_roi_max >= theta_roi)
        if cooldown_interval > 0 and cached_hazard > 0:
            s_haz = 0.0 if (frames_since_alert < cooldown_interval and not motion_override) else float(cached_hazard)
        else:
            s_haz = float(cached_hazard)

        score = a * s_vis + b * s_app + g_w * s_mot + d * s_haz
        if score < 1e-5:
            score = 0.0

        frames_since_inv += 1
        hb_forced = (cur_hb is not None) and (frames_since_inv >= cur_hb)
        invoke = bool(score >= threshold or hb_forced)
        invocations[t] = invoke

        if invoke:
            prev_hash, prev_emb, prev_gray = ch, ce, cg
            frames_since_inv = 0
            if hazard_oracle_per_frame is not None:
                if hazard_oracle_per_frame[t]:
                    cached_hazard = 1.0
                    frames_since_alert = 0
                else:
                    cached_hazard = 0.0
                    frames_since_alert = float("inf")

    return invocations, 0.0


def simulate_baseline_on_cache(
    cache: Dict[str, np.ndarray],
    method: str,
    params: Dict,
    vlm_service_s: float = 0.380,
) -> np.ndarray:
    """Run standardized baseline filter over cached clip features with optional adaptive 60/6 watchdog."""
    t_sec = cache["t_sec"]
    n = len(t_sec)
    inv = np.zeros(n, dtype=bool)
    use_wd = bool(params.get("adaptive_watchdog", False))
    t_amb = int(params.get("t_ambient", 60))
    t_act = int(params.get("t_active", 6))
    theta_act = float(params.get("theta_active", 0.02))
    g32_all = cache["gray32"].astype(np.float32)

    if method == "continuous":
        inv[:] = True
        return inv
    if method == "periodic":
        k = int(params["stride"])
        inv[::k] = True
        return inv
    if method == "framediff":
        tau = float(params["tau"])
        g32 = g32_all / 255.0
        ref = None
        hb_ref = None
        f_since = 0
        for i in range(n):
            if ref is None:
                inv[i] = True
                ref = g32[i]
                hb_ref = g32_all[i]
                f_since = 0
            else:
                hb_forced = False
                if use_wd:
                    s_mot = float(np.mean(np.abs(g32_all[i] - hb_ref) / 255.0))
                    cur_hb = t_act if s_mot >= theta_act else t_amb
                    f_since += 1
                    hb_forced = (f_since >= cur_hb)
                score = float(np.mean(np.abs(g32[i] - ref)))
                if score >= tau or hb_forced:
                    inv[i] = True
                    ref = g32[i]
                    hb_ref = g32_all[i]
                    f_since = 0
        return inv
    if method in ("exact_dhash", "thresh_dhash"):
        tau = 0.0 if method == "exact_dhash" else float(params["tau"])
        bits = cache["grad_h16"].astype(np.float32) > 0.0
        ref = None
        hb_ref = None
        f_since = 0
        for i in range(n):
            if ref is None:
                inv[i] = True
                ref = bits[i]
                hb_ref = g32_all[i]
                f_since = 0
            else:
                hb_forced = False
                if use_wd and method != "exact_dhash":
                    s_mot = float(np.mean(np.abs(g32_all[i] - hb_ref) / 255.0))
                    cur_hb = t_act if s_mot >= theta_act else t_amb
                    f_since += 1
                    hb_forced = (f_since >= cur_hb)
                dist = float(np.mean(bits[i] != ref))
                if ((dist > 0.0) if method == "exact_dhash" else (dist >= tau)) or hb_forced:
                    inv[i] = True
                    ref = bits[i]
                    hb_ref = g32_all[i]
                    f_since = 0
        return inv
    if method == "glimpse":
        # Compares vs last processed frame I_proc and limits frames-in-flight to 1
        delta_pix = int(params.get("pixel_delta", 20))
        tau = float(params["tau"])
        g80 = cache["g80"].astype(np.int16)
        ref = None
        hb_ref = None
        f_since = 0
        busy_until = -1.0
        for i in range(n):
            if ref is None:
                inv[i] = True
                ref = g80[i]
                hb_ref = g32_all[i]
                f_since = 0
                busy_until = float(t_sec[i]) + vlm_service_s
            else:
                hb_forced = False
                if use_wd:
                    s_mot = float(np.mean(np.abs(g32_all[i] - hb_ref) / 255.0))
                    cur_hb = t_act if s_mot >= theta_act else t_amb
                    f_since += 1
                    hb_forced = (f_since >= cur_hb)
                if float(t_sec[i]) >= busy_until - 1e-9:
                    changed = float(np.mean(np.abs(g80[i] - ref) >= delta_pix))
                    if changed >= tau or hb_forced:
                        inv[i] = True
                        ref = g80[i]
                        hb_ref = g32_all[i]
                        f_since = 0
                        busy_until = float(t_sec[i]) + vlm_service_s
        return inv
    if method == "reducto":
        feat_type = params.get("feature", "edge")
        tau = float(params["tau"])
        if feat_type == "edge":
            feats = cache["canny80_packed"]
            ref = None
            hb_ref = None
            f_since = 0
            for i in range(n):
                if ref is None:
                    inv[i] = True
                    ref = feats[i]
                    hb_ref = g32_all[i]
                    f_since = 0
                else:
                    hb_forced = False
                    if use_wd:
                        s_mot = float(np.mean(np.abs(g32_all[i] - hb_ref) / 255.0))
                        cur_hb = t_act if s_mot >= theta_act else t_amb
                        f_since += 1
                        hb_forced = (f_since >= cur_hb)
                    diff = float(np.mean(np.unpackbits(np.bitwise_xor(feats[i], ref))))
                    if diff >= tau or hb_forced:
                        inv[i] = True
                        ref = feats[i]
                        hb_ref = g32_all[i]
                        f_since = 0
        else:
            delta_pix = int(params.get("pixel_delta", 20))
            g80 = cache["g80"].astype(np.int16)
            ref = None
            hb_ref = None
            f_since = 0
            for i in range(n):
                if ref is None:
                    inv[i] = True
                    ref = g80[i]
                    hb_ref = g32_all[i]
                    f_since = 0
                else:
                    hb_forced = False
                    if use_wd:
                        s_mot = float(np.mean(np.abs(g32_all[i] - hb_ref) / 255.0))
                        cur_hb = t_act if s_mot >= theta_act else t_amb
                        f_since += 1
                        hb_forced = (f_since >= cur_hb)
                    diff = float(np.mean(np.abs(g80[i] - ref) >= delta_pix))
                    if diff >= tau or hb_forced:
                        inv[i] = True
                        ref = g80[i]
                        hb_ref = g32_all[i]
                        f_since = 0
        return inv
    if method == "visualclaw":
        h_dedup = int(params.get("h_dedup", 6))
        buf_len = int(params.get("buf_len", 8))
        tau = float(params["tau"])
        h8 = cache["grad_h8"].astype(np.float32) > 0.0
        descs = cache["vc_desc"].astype(np.float32)
        buf = deque(maxlen=buf_len)
        ref_d = None
        hb_ref = None
        f_since = 0
        for i in range(n):
            if ref_d is None:
                inv[i] = True
                buf.append(h8[i])
                ref_d = descs[i]
                hb_ref = g32_all[i]
                f_since = 0
            else:
                hb_forced = False
                if use_wd:
                    s_mot = float(np.mean(np.abs(g32_all[i] - hb_ref) / 255.0))
                    cur_hb = t_act if s_mot >= theta_act else t_amb
                    f_since += 1
                    hb_forced = (f_since >= cur_hb)
                min_ham = min(int(np.sum(h8[i] != b)) for b in buf)
                if min_ham <= h_dedup and not hb_forced:
                    continue
                score = float(np.clip(1.0 - float(np.dot(descs[i], ref_d)), 0.0, 1.0))
                if score >= tau or hb_forced:
                    inv[i] = True
                    buf.append(h8[i])
                    ref_d = descs[i]
                    hb_ref = g32_all[i]
                    f_since = 0
        return inv
    raise ValueError(f"Unknown baseline method: {method}")
