"""
Step 3 Hardware Measurement 2: Live Single-Worker Busy-Skip Case Study on Edge-Class GPU.

Runs microsoft/Florence-2-base (FP16, greedy num_beams=1) on CUDA across an
8-clip held-out test subset (up to 30 s per clip) under a real wall-clock busy-skip scheduler,
collecting three directly measured hardware & semantic quantities:
  1. Single-worker scheduler counts (N_req, N_acc, N_drop), VLM latency (mean, p95 ms),
     Peak VRAM (MiB), and measured GPU duty cycle (%).
  2. Live GPU board power telemetry polled every 1.0 s via `nvidia-smi` (`power.draw`),
     yielding measured idle baseline power (W), active run power (W), measured active-pass
     GPU energy per clip (J), and energy normalized per minute of video (J/min).
  3. Secondary semantic check: whether Florence-2 `<CAPTION>` outputs on accepted frames
     inside annotated event windows contain a ground-truth hazard/object keyword from that
     window's annotation (`live_gpu_caption_eval.csv`).

Outputs:
  - results/raw/live_gpu_scheduler.json
  - results/processed/live_gpu_scheduler_summary.csv
  - results/processed/live_gpu_caption_eval.csv
"""

import gc
import json
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Set

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor
import transformers.modeling_utils

transformers.modeling_utils.PreTrainedModel._supports_sdpa = False

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.vision.priority_gate import PrioritySceneGate
from src.vision.baselines import (
    ContinuousGate,
    PeriodicGate,
    GlimpseStyleGate,
    ReductoStyleGate,
    VisualClawStyleGate,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_PATH = os.path.join(BASE_DIR, "results", "processed", "dataset_manifest.csv")
TUNED_PATH = os.path.join(BASE_DIR, "results", "processed", "tuned_params.json")
VIA_ANN_PATH = os.path.join(BASE_DIR, "data", "viabench", "annotations", "proactive_reminder.json")
PAS_ANN_PATH = os.path.join(BASE_DIR, "data", "pasbench", "annotations", "test_annotations.csv")
OUT_JSON = os.path.join(BASE_DIR, "results", "raw", "live_gpu_scheduler.json")
OUT_CSV = os.path.join(BASE_DIR, "results", "processed", "live_gpu_scheduler_summary.csv")
OUT_CAP_CSV = os.path.join(BASE_DIR, "results", "processed", "live_gpu_caption_eval.csv")

NAV_TASKS = {
    "Obstacle Alert",
    "Active Avoidance",
    "Stairs Up/Down",
    "Staircase Up/Down",
    "Crossing to Other Side",
    "Crosswalk",
    "Pedestrian Traffic Light",
    "Road Branch",
    "Slope Up/Down",
    "Escalator",
    "Intersection Recognition",
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "in", "on", "at", "to", "for", "of", "with", "from", "by", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "and", "or", "but", "if", "while", "because",
    "there", "here", "this", "that", "these", "those", "it", "its", "you", "your", "please",
    "cautious", "careful", "warning", "ahead", "front", "left", "right", "side", "moving",
    "walking", "standing", "coming", "going", "near", "towards", "away", "keep", "stay",
    "slow", "down", "stop", "watch", "look", "alert", "risk", "clear", "shows", "visible",
    "not", "could", "can", "will", "should", "may", "begins", "reaches", "area", "path",
    "immediately", "fully", "until", "one", "two", "many", "some", "very",
}

SYNONYM_GROUPS = [
    {"person", "people", "pedestrian", "pedestrians", "man", "woman", "boy", "girl", "child", "kid", "human", "someone", "user"},
    {"car", "cars", "vehicle", "vehicles", "automobile", "sedan", "suv", "truck", "van", "bus", "taxi"},
    {"bicycle", "bicycles", "bike", "bikes", "cyclist", "cycling"},
    {"scooter", "scooters", "motorcycle", "motorbike", "moped"},
    {"stairs", "staircase", "step", "steps", "escalator", "stairway"},
    {"street", "road", "roadway", "crosswalk", "intersection", "crossing", "sidewalk", "pavement"},
    {"chair", "seat", "sofa", "couch", "bench", "stool"},
    {"table", "desk", "counter"},
    {"door", "doorway", "gate", "entrance"},
    {"kitchen", "stove", "oven", "sink", "knife", "pan", "pot", "boiling", "water"},
    {"fall", "falling", "fallen", "slip", "slipping", "trip", "tripping", "drop", "dropped", "floor", "ground"},
    {"pole", "post", "pillar", "bollard", "sign", "barrier", "rail", "handrail", "wall", "fence"},
    {"bag", "backpack", "box", "trash", "bin", "luggage", "cart", "trolley"},
]


def _expand_tokens(tokens: Set[str]) -> Set[str]:
    expanded = set(tokens)
    for tok in tokens:
        for grp in SYNONYM_GROUPS:
            if tok in grp:
                expanded |= grp
    return expanded


def extract_keywords(text: str) -> Set[str]:
    words = {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3 and w not in STOPWORDS}
    return _expand_tokens(words)


def load_clip_events(df_rows: List[pd.Series]) -> Dict[str, List[Dict]]:
    with open(VIA_ANN_PATH, "r", encoding="utf-8") as f:
        via_raw = json.load(f)
    via_map = {
        "via__" + k.replace("videos/reminder_vqa/", "").replace("/", "__").replace(".mp4", ""): v
        for k, v in via_raw.items()
    }
    pas_df = pd.read_csv(PAS_ANN_PATH).set_index("sample_id")
    events_by_clip: Dict[str, List[Dict]] = {}
    for row in df_rows:
        cid = str(row["clip_id"])
        evs = []
        if row["benchmark"] == "VIABench":
            for a in via_map[cid].get("annotations", []):
                if a.get("task") in NAV_TASKS and float(a["start_time"]) > 0.25:
                    raw_txt = f"{a.get('task', '')} {a.get('description', '')}"
                    evs.append({
                        "t_start": float(a["start_time"]),
                        "t_end": max(float(a["end_time"]), float(a["start_time"]) + 0.50),
                        "text": raw_txt,
                        "keywords": extract_keywords(raw_txt),
                    })
        else:
            sid = cid.replace("pas__", "")
            r = pas_df.loc[sid]
            if str(r["risk_status"]) == "risk":
                rs = float(r["risk_start_time_sec"])
                ac = float(r["accident_time_sec"])
                if rs >= 0.0 and ac >= rs:
                    raw_txt = f"{r.get('risk_reason', '')} {r.get('recommended_user_action', '')}"
                    evs.append({
                        "t_start": rs,
                        "t_end": max(ac, rs + 0.50),
                        "text": raw_txt,
                        "keywords": extract_keywords(raw_txt),
                    })
        events_by_clip[cid] = evs
    return events_by_clip


def load_clip_frames(video_path: str, max_seconds: float = 30.0, target_fps: float = 30.0, max_dim: int = 768):
    cap = cv2.VideoCapture(video_path)
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    stride = max(1, int(round(native_fps / target_fps))) if native_fps > target_fps + 0.5 else 1
    max_raw = int(round(max_seconds * native_fps))
    frames_full = []
    frames_prev = []
    t_secs = []
    raw_idx = 0
    while raw_idx < max_raw:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if raw_idx % stride == 0:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if max(h, w) > max_dim:
                s = max_dim / float(max(h, w))
                rgb_vlm = cv2.resize(rgb, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
            else:
                rgb_vlm = rgb
            prev = cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
            frames_full.append(Image.fromarray(rgb_vlm, mode="RGB"))
            frames_prev.append(Image.fromarray(prev, mode="RGB"))
            t_secs.append(raw_idx / native_fps)
        raw_idx += 1
    cap.release()
    return frames_full, frames_prev, t_secs


class NvidiaSmiSampler:
    """Polls `nvidia-smi --query-gpu=power.draw` at 1.0 s intervals."""

    def __init__(self):
        self.proc = None

    def start(self):
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,power.draw,utilization.gpu", "--format=csv,noheader,nounits", "-l", "1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    @staticmethod
    def _single_sample() -> Dict:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=timestamp,power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {"timestamp": parts[0], "power_w": float(parts[1]), "util_pct": float(parts[2])}

    def stop(self) -> List[Dict]:
        samples = []
        if self.proc is not None:
            self.proc.terminate()
            try:
                out, _ = self.proc.communicate(timeout=3)
            except Exception:
                self.proc.kill()
                out, _ = self.proc.communicate()
            self.proc = None
            for ln in out.splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 3:
                    try:
                        samples.append({"timestamp": parts[0], "power_w": float(parts[1]), "util_pct": float(parts[2])})
                    except ValueError:
                        pass
        if not samples:
            try:
                samples.append(self._single_sample())
            except Exception:
                pass
        return samples


class SightLineWrapper:
    def __init__(self, name: str, gate: PrioritySceneGate, closed_loop: bool = True):
        self.name = name
        self.gate = gate
        self.closed_loop = closed_loop

    def reset(self):
        self.gate.reset()

    def step(self, frame_idx: int, t_sec: float, img: Image.Image, vlm_busy_until_sec: float = -1.0):
        trig, score, _ = self.gate.evaluate_change(img)
        return trig, score

    def on_worker_caption(self, text: str):
        if self.closed_loop:
            words = [w.strip(".,!?:;").lower() for w in text.split()]
            self.gate.update_hazard_state(words)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live Florence-2 scheduler verification.")

    tuned = json.load(open(TUNED_PATH, "r", encoding="utf-8")) if os.path.exists(TUNED_PATH) else {}

    # Deterministic 8-clip held-out test case study across channel-disjoint VIABench + PaSBench (<=30s each)
    df_m = pd.read_csv(MANIFEST_PATH)
    df_test = df_m[df_m["split"] == "test"].copy()
    selected_rows = []
    # Pick 4 VIABench clips spanning all 3 held-out channels (5_douyin_1_c, 6_youtube_c, 7_youtube_shorts_c)
    for ch in ["5_douyin_1_c", "6_youtube_c", "7_youtube_shorts_c"]:
        sub = df_test[(df_test["benchmark"] == "VIABench") & (df_test["stratum"] == ch)].sort_values("clip_id")
        if len(sub) > 0:
            selected_rows.append(sub.iloc[0])
    # Add a second YouTube VIABench clip with >= 25 s duration for multi-event coverage
    yt_extra = df_test[(df_test["benchmark"] == "VIABench") & (df_test["stratum"] == "6_youtube_c") & (df_test["duration_sec"] >= 25.0)].sort_values("clip_id")
    if len(yt_extra) > 1:
        selected_rows.append(yt_extra.iloc[1])
    # Add 3 PaSBench risk clips + 1 PaSBench no_risk clip
    pas_risk = df_test[(df_test["benchmark"] == "PaSBench-Video") & (df_test["risk_status"] == "risk")].sort_values("clip_id")
    for idx in range(min(3, len(pas_risk))):
        selected_rows.append(pas_risk.iloc[idx])
    pas_norisk = df_test[(df_test["benchmark"] == "PaSBench-Video") & (df_test["risk_status"] == "no_risk")].sort_values("clip_id")
    if len(pas_norisk) > 0:
        selected_rows.append(pas_norisk.iloc[0])

    events_by_clip = load_clip_events(selected_rows)
    print(f"Selected {len(selected_rows)} held-out clips for live Florence-2 RTX 2050 case study.", flush=True)

    # Measure idle RTX 2050 board power (5 s at 1 s intervals) before model load
    sampler = NvidiaSmiSampler()
    sampler.start()
    time.sleep(5.2)
    idle_samples = sampler.stop()
    idle_power_w = float(np.mean([s["power_w"] for s in idle_samples])) if idle_samples else 0.0
    print(f"RTX 2050 idle baseline power (1s poll, n={len(idle_samples)}): {idle_power_w:.2f} W", flush=True)

    # Load Florence-2-base once
    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        "microsoft/Florence-2-base",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        attn_implementation="eager",
    ).to("cuda").eval()
    processor = AutoProcessor.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True)
    load_s = time.perf_counter() - t_load0
    startup_vram_mib = torch.cuda.memory_allocated(0) / (1024**2)
    print(f"Florence-2 loaded on {torch.cuda.get_device_name(0)} in {load_s:.2f}s (VRAM: {startup_vram_mib:.1f} MiB)", flush=True)

    def run_vlm(img_full: Image.Image, task: str = "<CAPTION>"):
        t0 = time.perf_counter()
        inputs = processor(text=task, images=img_full, return_tensors="pt").to("cuda", torch.float16)
        with torch.inference_mode():
            out_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=48,
                num_beams=1,
            )
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        txt = processor.batch_decode(out_ids, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(txt, task=task, image_size=(img_full.width, img_full.height))
        return ms, str(parsed.get(task, ""))

    # Warmup
    run_vlm(Image.new("RGB", (320, 240), (128, 128, 128)), "<CAPTION>")
    torch.cuda.reset_peak_memory_stats(0)

    gl_tau = float(tuned.get("glimpse", {}).get("tau", 0.02))
    gl_wd_tau = float(tuned.get("glimpse_wd", {}).get("tau", 0.02))
    red_wd = tuned.get("reducto_wd", {"feature": "pixel", "tau": 0.06})
    vc_tau = float(tuned.get("visualclaw", {}).get("tau", 0.04))
    e_p = tuned.get("endurance", {"tau": 0.22, "eps": 7.0, "t_amb": 60, "t_act": 6, "t_cool": 6})
    s_p = tuned.get("sightline_plus", {"tau": 0.18, "eps": 7.0, "t_amb": 60, "t_act": 6, "t_cool": 6})

    def make_configs():
        return [
            ("Continuous (30 fps)", ContinuousGate()),
            ("Periodic (k=12)", PeriodicGate(12)),
            (f"Glimpse-style ({gl_tau:.2f})", GlimpseStyleGate(frac_threshold=gl_tau, adaptive_watchdog=False)),
            (f"Glimpse-style ({gl_wd_tau:.2f}) + WD", GlimpseStyleGate(frac_threshold=gl_wd_tau, adaptive_watchdog=True)),
            (f"Reducto-style ({red_wd['feature']}, {red_wd['tau']:.2f}) + WD", ReductoStyleGate(feature=red_wd["feature"], threshold=float(red_wd["tau"]), adaptive_watchdog=True)),
            (f"VisualClaw-style ({vc_tau:.2f})", VisualClawStyleGate(threshold=vc_tau, adaptive_watchdog=False)),
            (
                f"SightLine Endurance Open-Loop ({e_p['tau']:.2f})",
                SightLineWrapper(
                    "SightLine Endurance Open-Loop",
                    PrioritySceneGate(
                        alpha=0.25, beta=0.20, gamma=0.30, delta=0.25,
                        threshold=float(e_p["tau"]), eps=float(e_p["eps"]),
                        heartbeat_interval=int(e_p["t_amb"]), t_ambient=int(e_p["t_amb"]), t_active=int(e_p["t_act"]),
                        cooldown_interval=int(e_p["t_cool"]), adaptive_watchdog=True,
                        use_2d_hash=False, use_roi_motion=False,
                    ),
                    closed_loop=False,
                ),
            ),
            (
                f"SightLine Endurance Closed-Loop ({e_p['tau']:.2f})",
                SightLineWrapper(
                    "SightLine Endurance Closed-Loop",
                    PrioritySceneGate(
                        alpha=0.25, beta=0.20, gamma=0.30, delta=0.25,
                        threshold=float(e_p["tau"]), eps=float(e_p["eps"]),
                        heartbeat_interval=int(e_p["t_amb"]), t_ambient=int(e_p["t_amb"]), t_active=int(e_p["t_act"]),
                        cooldown_interval=int(e_p["t_cool"]), adaptive_watchdog=True,
                        use_2d_hash=False, use_roi_motion=False,
                    ),
                    closed_loop=True,
                ),
            ),
            (
                f"SightLine++ Closed-Loop ({s_p['tau']:.2f})",
                SightLineWrapper(
                    "SightLine++ Closed-Loop",
                    PrioritySceneGate(
                        alpha=0.25, beta=0.20, gamma=0.30, delta=0.25,
                        threshold=float(s_p["tau"]), eps=float(s_p["eps"]),
                        heartbeat_interval=int(s_p["t_amb"]), t_ambient=int(s_p["t_amb"]), t_active=int(s_p["t_act"]),
                        cooldown_interval=int(s_p["t_cool"]), adaptive_watchdog=True,
                        use_2d_hash=True, use_roi_motion=True, roi_grid=4,
                    ),
                    closed_loop=True,
                ),
            ),
        ]

    raw_runs = []
    cap_eval_rows = []
    for row in selected_rows:
        cid = str(row["clip_id"])
        vpath = os.path.join(BASE_DIR, row["rel_path"])
        frames_full, frames_prev, t_secs = load_clip_frames(vpath, max_seconds=30.0, target_fps=30.0)
        seq_dur = float(t_secs[-1] - t_secs[0] + (1.0 / 30.0)) if t_secs else 0.0
        clip_evs = [e for e in events_by_clip[cid] if e["t_start"] <= seq_dur]
        print(f"\n=== Live GPU Clip: {cid} ({len(frames_full)} frames, {seq_dur:.2f}s, {len(clip_evs)} events<=30s) ===", flush=True)

        for cname, gate_obj in make_configs():
            gate_obj.reset()
            n_req = 0
            n_acc = 0
            n_drop = 0
            worker_busy_until = -1.0
            vlm_lat_ms = []
            gate_lat_ms = []
            accepted_captions = []

            sampler.start()
            t_wall0 = time.perf_counter()
            for idx, (img_full, img_prev, t_s) in enumerate(zip(frames_full, frames_prev, t_secs)):
                tg0 = time.perf_counter()
                if isinstance(gate_obj, GlimpseStyleGate):
                    trig, _ = gate_obj.step(idx, t_s, img_prev, vlm_busy_until_sec=worker_busy_until)
                else:
                    trig, _ = gate_obj.step(idx, t_s, img_prev)
                gate_lat_ms.append((time.perf_counter() - tg0) * 1000.0)

                if trig:
                    n_req += 1
                    if t_s < worker_busy_until - 1e-9:
                        n_drop += 1
                        continue
                    n_acc += 1
                    ms, cap_txt = run_vlm(img_full, "<CAPTION>")
                    vlm_lat_ms.append(ms)
                    worker_busy_until = t_s + (ms / 1000.0)
                    if hasattr(gate_obj, "on_worker_accept"):
                        gate_obj.on_worker_accept(idx, t_s, img_prev)
                    if hasattr(gate_obj, "on_worker_caption"):
                        gate_obj.on_worker_caption(cap_txt)
                    accepted_captions.append({"frame": idx, "t_sec": round(t_s, 3), "ms": round(ms, 1), "caption": cap_txt})

            wall_elapsed_s = time.perf_counter() - t_wall0
            power_samples = sampler.stop()
            p_vals = [s["power_w"] for s in power_samples] if power_samples else [idle_power_w]
            mean_power_w = float(np.mean(p_vals))
            peak_power_w = float(np.max(p_vals))
            measured_active_run_j = mean_power_w * wall_elapsed_s
            total_gpu_s = sum(vlm_lat_ms) / 1000.0
            # Stream-paced GPU energy combining measured active run energy and measured idle GPU power over remaining stream time
            idle_rem_s = max(0.0, seq_dur - total_gpu_s)
            stream_projected_j = measured_active_run_j + idle_power_w * idle_rem_s

            gpu_duty_pct = min(100.0, (total_gpu_s / seq_dur) * 100.0) if seq_dur > 0 else 0.0
            suppr_pct = (1.0 - n_req / len(frames_full)) * 100.0 if frames_full else 0.0
            drop_pct = (n_drop / n_req) * 100.0 if n_req > 0 else 0.0
            mean_vlm = float(np.mean(vlm_lat_ms)) if vlm_lat_ms else 0.0
            p95_vlm = float(np.percentile(vlm_lat_ms, 95)) if vlm_lat_ms else 0.0
            mean_g = float(np.mean(gate_lat_ms)) if gate_lat_ms else 0.0

            # Score secondary semantic metric: Florence-2 caption keyword match within event windows
            ev_cov = 0
            ev_cap_match = 0
            for ev in clip_evs:
                in_win_caps = [c for c in accepted_captions if ev["t_start"] - 1e-6 <= c["t_sec"] <= ev["t_end"] + 1e-6]
                if in_win_caps:
                    ev_cov += 1
                    matched = any(
                        bool(ev["keywords"] & extract_keywords(c["caption"]))
                        for c in in_win_caps
                    )
                    if matched:
                        ev_cap_match += 1
                cap_eval_rows.append({
                    "clip_id": cid,
                    "config": cname,
                    "t_start": round(ev["t_start"], 2),
                    "t_end": round(ev["t_end"], 2),
                    "window_covered": int(len(in_win_caps) > 0),
                    "caption_keyword_matched": int(bool(in_win_caps and any(bool(ev["keywords"] & extract_keywords(c["caption"])) for c in in_win_caps))),
                    "first_caption": in_win_caps[0]["caption"] if in_win_caps else "",
                })

            print(
                f"  {cname:<44} | Supp={suppr_pct:5.1f}% | Duty={gpu_duty_pct:5.1f}% | Drop={drop_pct:4.1f}% | P={mean_power_w:5.1f}W ({measured_active_run_j:5.1f}J run) | Cov={ev_cov}/{len(clip_evs)} Cap={ev_cap_match}/{len(clip_evs)}",
                flush=True,
            )
            raw_runs.append({
                "clip_id": cid,
                "benchmark": str(row["benchmark"]),
                "risk_status": str(row["risk_status"]),
                "total_frames": len(frames_full),
                "duration_sec": round(seq_dur, 3),
                "config": cname,
                "n_req": n_req,
                "n_acc": n_acc,
                "n_drop": n_drop,
                "suppression_pct": round(suppr_pct, 2),
                "drop_rate_pct": round(drop_pct, 2),
                "mean_gate_ms": round(mean_g, 3),
                "mean_vlm_ms": round(mean_vlm, 2),
                "p95_vlm_ms": round(p95_vlm, 2),
                "gpu_duty_pct": round(gpu_duty_pct, 2),
                "wall_elapsed_s": round(wall_elapsed_s, 3),
                "mean_power_w": round(mean_power_w, 2),
                "peak_power_w": round(peak_power_w, 2),
                "measured_active_run_j": round(measured_active_run_j, 2),
                "stream_energy_j": round(stream_projected_j, 2),
                "n_power_samples": len(power_samples),
                "events_in_clip": len(clip_evs),
                "events_covered": ev_cov,
                "events_caption_matched": ev_cap_match,
                "power_samples": power_samples,
                "sample_captions": accepted_captions[:5],
            })
        del frames_full, frames_prev
        gc.collect()

    peak_vram_mib = torch.cuda.max_memory_allocated(0) / (1024**2)
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_device": torch.cuda.get_device_name(0),
        "model": "microsoft/Florence-2-base (FP16, greedy num_beams=1)",
        "idle_baseline_power_w": round(idle_power_w, 2),
        "idle_samples": idle_samples,
        "load_time_s": round(load_s, 2),
        "startup_vram_mib": round(startup_vram_mib, 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "n_clips": len(selected_rows),
        "runs": raw_runs,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    df_runs = pd.DataFrame([{k: v for k, v in r.items() if k not in ("power_samples", "sample_captions")} for r in raw_runs])
    summary = (
        df_runs.groupby("config", sort=False)
        .agg(
            clips=("clip_id", "count"),
            total_video_s=("duration_sec", "sum"),
            mean_n_req=("n_req", "mean"),
            mean_n_acc=("n_acc", "mean"),
            mean_n_drop=("n_drop", "mean"),
            mean_suppression_pct=("suppression_pct", "mean"),
            mean_drop_rate_pct=("drop_rate_pct", "mean"),
            mean_vlm_ms=("mean_vlm_ms", "mean"),
            mean_gpu_duty_pct=("gpu_duty_pct", "mean"),
            mean_power_w=("mean_power_w", "mean"),
            mean_active_j_per_clip=("measured_active_run_j", "mean"),
            mean_stream_j_per_clip=("stream_energy_j", "mean"),
            events_total=("events_in_clip", "sum"),
            events_covered=("events_covered", "sum"),
            events_caption_matched=("events_caption_matched", "sum"),
        )
        .reset_index()
    )
    summary["event_cov_pct"] = (summary["events_covered"] / summary["events_total"].replace(0, np.nan) * 100.0).round(1)
    summary["caption_match_total_pct"] = (summary["events_caption_matched"] / summary["events_total"].replace(0, np.nan) * 100.0).round(1)
    summary["caption_match_given_cov_pct"] = (summary["events_caption_matched"] / summary["events_covered"].replace(0, np.nan) * 100.0).round(1)
    summary.to_csv(OUT_CSV, index=False)
    pd.DataFrame(cap_eval_rows).to_csv(OUT_CAP_CSV, index=False)
    print(f"\nSaved live GPU scheduler results -> {OUT_JSON}, {OUT_CSV}, {OUT_CAP_CSV} (Peak VRAM: {peak_vram_mib:.1f} MiB)")


if __name__ == "__main__":
    main()
