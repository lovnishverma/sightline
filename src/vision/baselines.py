"""
Baseline & Comparative Scene-Gating Implementations for SightLine Empirical Evaluation.

Implements standardized streaming gates operating on preview frames (RGB/PIL):
  - ContinuousBaseline: ungated (every frame triggers)
  - PeriodicBaseline: fixed stride k
  - NaiveFrameDiffGate: L1 mean absolute grayscale diff vs reference I_{tp}
  - ExactDHashGate: 1D 256-bit dHash (eps=0), fires on >=1 bit flip vs I_{tp}
  - ThresholdDHashGate: 1D 256-bit dHash (eps=0), fires on Hamming distance >= tau vs I_{tp}
  - GlimpseStyleGate: Chen et al. (SenSys 2015) - pixel/MAD change vs last *processed* frame
    with <= 1 frame in flight (ignores arrivals while worker is busy; updates reference
    with completed processed frame). Note: does NOT use I_t - I_{t-1} drift-blind differencing.
  - ReductoStyleGate: Li et al. (SIGCOMM 2020) - lightweight low-level feature differencing
    (Canny edge-map diff or pixel diff fraction against last invoked frame).
  - VisualClawStyleGate: Tu et al. (arXiv:2606.16295, 2026) - cascaded gate combining
    64-bit dHash rolling-buffer deduplication (min Hamming <= h_dedup skips) + 128-D CPU
    descriptor (HSV/RGB histogram + edge density + mean luma) distance >= tau.
"""

from collections import deque
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def _to_rgb_array(img: Image.Image) -> np.ndarray:
    if isinstance(img, np.ndarray):
        return img
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _gray32_pil(img_arr: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(img_arr, mode="RGB")
    return np.array(pil.resize((32, 32), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)


def _dhash_bits(img_arr: np.ndarray, size: int = 16, eps: float = 0.0) -> np.ndarray:
    if size == 16:
        pil = Image.fromarray(img_arr, mode="RGB")
        resized = np.array(pil.resize((17, 16), Image.Resampling.LANCZOS).convert("L"), dtype=np.float32)
    else:
        g = cv2.resize(cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY), (80, 60), interpolation=cv2.INTER_AREA)
        resized = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    diff = resized[:, :-1] - resized[:, 1:]
    return (diff > eps).flatten() if eps > 0.0 else (diff > 0.0).flatten()


class _AdaptiveWatchdog60_6:
    """Shared adaptive 60/6 heartbeat matching SightLine Endurance motion cadence."""

    def __init__(self, enabled: bool = False, t_ambient: int = 60, t_active: int = 6, theta_active: float = 0.02):
        self.enabled = enabled
        self.t_ambient = t_ambient
        self.t_active = t_active
        self.theta_active = theta_active
        self.ref_gray32: Optional[np.ndarray] = None
        self.frames_since_trig: int = 0

    def reset(self):
        self.ref_gray32 = None
        self.frames_since_trig = 0

    def init_ref(self, img_arr: np.ndarray):
        self.ref_gray32 = _gray32_pil(img_arr)
        self.frames_since_trig = 0

    def check_forced(self, img_arr: np.ndarray) -> bool:
        if not self.enabled or self.ref_gray32 is None:
            return False
        g32 = _gray32_pil(img_arr)
        s_mot = float(np.mean(np.abs(g32 - self.ref_gray32) / 255.0))
        cur_hb = self.t_active if s_mot >= self.theta_active else self.t_ambient
        self.frames_since_trig += 1
        return bool(self.frames_since_trig >= cur_hb)

    def on_trigger(self, img_arr: np.ndarray):
        if self.enabled:
            self.ref_gray32 = _gray32_pil(img_arr)
            self.frames_since_trig = 0


class BaseGate:
    name: str = "base"

    def reset(self):
        raise NotImplementedError

    def step(
        self, frame_idx: int, t_sec: float, img: Image.Image, vlm_busy_until_sec: float = -1.0
    ) -> Tuple[bool, float]:
        """Return (should_trigger_gate, change_score)."""
        raise NotImplementedError

    def on_worker_accept(self, frame_idx: int, t_sec: float, img: Image.Image):
        """Optional hook called when downstream worker accepts triggered frame."""
        pass


class ContinuousGate(BaseGate):
    name = "Continuous (Ungated)"

    def reset(self):
        pass

    def step(self, frame_idx: int, t_sec: float, img: Image.Image, vlm_busy_until_sec: float = -1.0) -> Tuple[bool, float]:
        return True, 1.0


class PeriodicGate(BaseGate):
    def __init__(self, stride: int = 6):
        self.stride = stride
        self.name = f"Periodic (k={stride})"

    def reset(self):
        pass

    def step(self, frame_idx: int, t_sec: float, img: Image.Image, vlm_busy_until_sec: float = -1.0) -> Tuple[bool, float]:
        trig = (frame_idx % self.stride) == 0
        return trig, 1.0 if trig else 0.0


class NaiveFrameDiffGate(BaseGate):
    def __init__(self, threshold: float = 0.08, adaptive_watchdog: bool = False):
        self.threshold = threshold
        self.wd = _AdaptiveWatchdog60_6(enabled=adaptive_watchdog)
        self.name = f"Naive Frame-Diff (tau={threshold:.2f}{', +WD 60/6' if adaptive_watchdog else ''})"
        self.ref_gray: Optional[np.ndarray] = None

    def reset(self):
        self.ref_gray = None
        self.wd.reset()

    def step(self, frame_idx: int, t_sec: float, img: Image.Image, vlm_busy_until_sec: float = -1.0) -> Tuple[bool, float]:
        arr = _to_rgb_array(img)
        g = _gray32_pil(arr) / 255.0
        if self.ref_gray is None:
            self.ref_gray = g
            self.wd.init_ref(arr)
            return True, 1.0
        score = float(np.mean(np.abs(g - self.ref_gray)))
        hb_forced = self.wd.check_forced(arr)
        trig = (score >= self.threshold) or hb_forced
        if trig:
            self.ref_gray = g
            self.wd.on_trigger(arr)
        return trig, score


class ExactDHashGate(BaseGate):
    def __init__(self, size: int = 16):
        self.size = size
        self.name = "Exact dHash (eps=0)"
        self.ref_hash: Optional[np.ndarray] = None

    def reset(self):
        self.ref_hash = None

    def step(self, frame_idx: int, t_sec: float, img: Image.Image, vlm_busy_until_sec: float = -1.0) -> Tuple[bool, float]:
        arr = _to_rgb_array(img)
        h = _dhash_bits(arr, size=self.size, eps=0.0)
        if self.ref_hash is None:
            self.ref_hash = h
            return True, 1.0
        score = float(np.mean(h != self.ref_hash))
        trig = score > 0.0
        if trig:
            self.ref_hash = h
        return trig, score


class ThresholdDHashGate(BaseGate):
    def __init__(self, threshold: float = 0.18, size: int = 16, adaptive_watchdog: bool = False):
        self.threshold = threshold
        self.size = size
        self.wd = _AdaptiveWatchdog60_6(enabled=adaptive_watchdog)
        self.name = f"1D Threshold dHash (eps=0, tau={threshold:.2f}{', +WD 60/6' if adaptive_watchdog else ''})"
        self.ref_hash: Optional[np.ndarray] = None

    def reset(self):
        self.ref_hash = None
        self.wd.reset()

    def step(self, frame_idx: int, t_sec: float, img: Image.Image, vlm_busy_until_sec: float = -1.0) -> Tuple[bool, float]:
        arr = _to_rgb_array(img)
        h = _dhash_bits(arr, size=self.size, eps=0.0)
        if self.ref_hash is None:
            self.ref_hash = h
            self.wd.init_ref(arr)
            return True, 1.0
        score = float(np.mean(h != self.ref_hash))
        hb_forced = self.wd.check_forced(arr)
        trig = (score >= self.threshold) or hb_forced
        if trig:
            self.ref_hash = h
            self.wd.on_trigger(arr)
        return trig, score


class GlimpseStyleGate(BaseGate):
    """
    Glimpse-style trigger filter (Chen et al., ACM SenSys 2015):
      - Compares incoming frame pixel difference against the last *processed* frame I_proc
        (never I_{t-1}).
      - Limits in-flight frames to 1: while the worker is busy (t_sec < vlm_busy_until_sec),
        does not dispatch additional frames; updates I_proc only when worker accepts.
    """

    def __init__(self, pixel_delta: int = 20, frac_threshold: float = 0.08, adaptive_watchdog: bool = False):
        self.pixel_delta = pixel_delta
        self.frac_threshold = frac_threshold
        self.wd = _AdaptiveWatchdog60_6(enabled=adaptive_watchdog)
        self.name = f"Glimpse-style (1-in-flight, tau={frac_threshold:.2f}{', +WD 60/6' if adaptive_watchdog else ''})"
        self.last_proc_gray: Optional[np.ndarray] = None

    def reset(self):
        self.last_proc_gray = None
        self.wd.reset()

    def step(self, frame_idx: int, t_sec: float, img: Image.Image, vlm_busy_until_sec: float = -1.0) -> Tuple[bool, float]:
        arr = _to_rgb_array(img)
        hb_forced = self.wd.check_forced(arr)
        if t_sec < vlm_busy_until_sec - 1e-9:
            return False, 0.0
        g = cv2.resize(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), (80, 60), interpolation=cv2.INTER_AREA).astype(np.int16)
        if self.last_proc_gray is None:
            return True, 1.0
        changed_frac = float(np.mean(np.abs(g - self.last_proc_gray) >= self.pixel_delta))
        return bool((changed_frac >= self.frac_threshold) or hb_forced), changed_frac

    def on_worker_accept(self, frame_idx: int, t_sec: float, img: Image.Image):
        arr = _to_rgb_array(img)
        self.last_proc_gray = cv2.resize(
            cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), (80, 60), interpolation=cv2.INTER_AREA
        ).astype(np.int16)
        self.wd.on_trigger(arr)


class ReductoStyleGate(BaseGate):
    """
    Reducto-style low-level feature filter (Li et al., ACM SIGCOMM 2020):
      - Uses cheap low-level difference features ('edge' Canny fraction or 'pixel' diff fraction)
        against reference frame I_{tp}.
    """

    def __init__(self, feature: str = "edge", threshold: float = 0.12, adaptive_watchdog: bool = False):
        self.feature = feature
        self.threshold = threshold
        self.wd = _AdaptiveWatchdog60_6(enabled=adaptive_watchdog)
        self.name = f"Reducto-style ({feature}, tau={threshold:.2f}{', +WD 60/6' if adaptive_watchdog else ''})"
        self.ref_feat: Optional[np.ndarray] = None

    def reset(self):
        self.ref_feat = None
        self.wd.reset()

    def _extract(self, arr: np.ndarray) -> np.ndarray:
        g = cv2.resize(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), (80, 60), interpolation=cv2.INTER_AREA)
        if self.feature == "edge":
            return (cv2.Canny(g, 80, 160) > 0).astype(np.uint8)
        return g.astype(np.int16)

    def step(self, frame_idx: int, t_sec: float, img: Image.Image, vlm_busy_until_sec: float = -1.0) -> Tuple[bool, float]:
        arr = _to_rgb_array(img)
        feat = self._extract(arr)
        if self.ref_feat is None:
            self.ref_feat = feat
            self.wd.init_ref(arr)
            return True, 1.0
        if self.feature == "edge":
            score = float(np.mean(feat != self.ref_feat))
        else:
            score = float(np.mean(np.abs(feat - self.ref_feat) >= 20))
        hb_forced = self.wd.check_forced(arr)
        trig = (score >= self.threshold) or hb_forced
        if trig:
            self.ref_feat = feat
            self.wd.on_trigger(arr)
        return trig, score


class VisualClawStyleGate(BaseGate):
    """
    VisualClaw-style Cascaded Encoding Gate (Tu et al., arXiv:2606.16295, 2026):
      - Reimplemented approximation combining 64-bit horizontal dHash rolling buffer
        (min Hamming <= h_dedup skips) + 50-D CPU scene descriptor (48-D HSV hist +
        edge density + normalized mean luminance). Note: original paper uses 128-D stats.
    """

    def __init__(self, h_dedup: int = 6, buf_len: int = 8, threshold: float = 0.12, adaptive_watchdog: bool = False):
        self.h_dedup = h_dedup
        self.buf_len = buf_len
        self.threshold = threshold
        self.wd = _AdaptiveWatchdog60_6(enabled=adaptive_watchdog)
        self.name = f"VisualClaw-style (h<={h_dedup}, tau={threshold:.2f}{', +WD 60/6' if adaptive_watchdog else ''})"
        self.hash_buf: deque = deque(maxlen=buf_len)
        self.ref_desc: Optional[np.ndarray] = None

    def reset(self):
        self.hash_buf.clear()
        self.ref_desc = None
        self.wd.reset()

    def _descriptor(self, arr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
        hist = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
        hist /= (np.linalg.norm(hist) + 1e-7)

        g = cv2.resize(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), (64, 48), interpolation=cv2.INTER_AREA)
        edge_density = float(np.mean(cv2.Canny(g, 80, 160) > 0))
        luma = float(np.mean(g) / 255.0)
        desc = np.concatenate([hist * 0.85, np.array([edge_density * 0.4, luma * 0.3], dtype=np.float32)])
        desc /= (np.linalg.norm(desc) + 1e-7)
        return desc

    def step(self, frame_idx: int, t_sec: float, img: Image.Image, vlm_busy_until_sec: float = -1.0) -> Tuple[bool, float]:
        arr = _to_rgb_array(img)
        h64 = _dhash_bits(arr, size=8, eps=0.0)
        if self.ref_desc is None:
            self.hash_buf.append(h64)
            self.ref_desc = self._descriptor(arr)
            self.wd.init_ref(arr)
            return True, 1.0

        hb_forced = self.wd.check_forced(arr)
        min_ham = min(int(np.sum(h64 != hb)) for hb in self.hash_buf)
        if min_ham <= self.h_dedup and not hb_forced:
            return False, 0.0

        desc = self._descriptor(arr)
        score = float(np.clip(1.0 - float(np.dot(desc, self.ref_desc)), 0.0, 1.0))
        trig = (score >= self.threshold) or hb_forced
        if trig:
            self.hash_buf.append(h64)
            self.ref_desc = desc
            self.wd.on_trigger(arr)
        return trig, score
