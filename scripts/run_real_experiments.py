"""
Step 2 Real-Data Empirical Benchmark, Baselines, Tuning-vs-Test Split Evaluation,
Bootstrap 95% CIs, and 5-Axis Component Ablations on VIABench + PaSBench-Video.

Outputs (saved cleanly under results/):
  - results/processed/tuned_params.json
  - results/raw/real_tuning_sweep.json
  - results/raw/real_test_baselines_per_clip.csv
  - results/processed/real_test_baselines_summary.csv
  - results/processed/real_test_baselines_json.json
  - results/raw/real_test_ablations_per_clip.csv
  - results/processed/real_test_ablations_summary.csv
"""

import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.real_feature_cache import (
    simulate_baseline_on_cache,
    simulate_sightline_on_cache,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_PATH = os.path.join(BASE_DIR, "results", "processed", "dataset_manifest.csv")
CACHE_DIR = os.path.join(BASE_DIR, "data", "cache")
VIA_ANN_PATH = os.path.join(BASE_DIR, "data", "viabench", "annotations", "proactive_reminder.json")
PAS_ANN_PATH = os.path.join(BASE_DIR, "data", "pasbench", "annotations", "test_annotations.csv")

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

VLM_SERVICE_S = 0.380  # Reference single-worker Florence-2 FP16 service time (measured live in Step 3 too)
BOOT_SEED = 42
N_BOOT = 10000


def apply_busy_skip(inv: np.ndarray, t_sec: np.ndarray, service_s: float = VLM_SERVICE_S) -> np.ndarray:
    """Simulate real single-worker busy-skip scheduler over triggered frames."""
    acc = np.zeros_like(inv, dtype=bool)
    busy_until = -1.0
    for i in np.flatnonzero(inv):
        t = float(t_sec[i])
        if t >= busy_until - 1e-9:
            acc[i] = True
            busy_until = t + service_s
    return acc


def load_benchmark_ground_truth(df_m: pd.DataFrame):
    """Build per-clip ground-truth event lists from VIABench & PaSBench annotations."""
    with open(VIA_ANN_PATH, "r", encoding="utf-8") as f:
        via_raw = json.load(f)
    # Map clip_id -> key in via_raw
    via_map = {
        "via__" + k.replace("videos/reminder_vqa/", "").replace("/", "__").replace(".mp4", ""): v
        for k, v in via_raw.items()
    }
    pas_df = pd.read_csv(PAS_ANN_PATH).set_index("sample_id")

    gt_by_clip = {}
    for _, row in df_m.iterrows():
        cid = row["clip_id"]
        if row["benchmark"] == "VIABench":
            anns = via_map[cid].get("annotations", [])
            events = []
            for a in anns:
                if a.get("task") in NAV_TASKS:
                    st = float(a["start_time"])
                    en = float(a["end_time"])
                    if st > 0.25:  # exclude t=0 startup artifacts
                        events.append({"t_start": st, "t_end": max(st, en), "task": a.get("task")})
            gt_by_clip[cid] = {"benchmark": "VIABench", "risk_status": "risk_events", "events": events}
        else:
            sid = cid.replace("pas__", "")
            r = pas_df.loc[sid]
            rstat = str(r["risk_status"])
            events = []
            if rstat == "risk":
                rs = float(r["risk_start_time_sec"])
                ac = float(r["accident_time_sec"])
                if rs >= 0.0 and ac >= rs:
                    events.append({"t_start": rs, "t_end": ac, "task": str(r["dataset"])})
            gt_by_clip[cid] = {"benchmark": "PaSBench-Video", "risk_status": rstat, "events": events}
    return gt_by_clip


def score_clip(
    inv: np.ndarray,
    acc: np.ndarray,
    t_sec: np.ndarray,
    gt: Dict,
    w6_s: float = 0.20,
    w15_s: float = 0.50,
) -> Dict:
    """Compute per-clip gate-trigger and worker-accepted safety, delay, false-alert, and load metrics."""
    n = len(t_sec)
    dur_s = float(t_sec[-1] - t_sec[0] + (1.0 / 30.0)) if n > 0 else 0.0
    n_req = int(np.sum(inv))
    n_acc = int(np.sum(acc))
    n_drop = n_req - n_acc
    supp_pct = (1.0 - n_req / n) * 100.0 if n > 0 else 0.0
    drop_pct = (n_drop / n_req) * 100.0 if n_req > 0 else 0.0
    gpu_duty_pct = min(100.0, (n_acc * VLM_SERVICE_S / dur_s) * 100.0) if dur_s > 0 else 0.0

    # Dynamic false-alert rate on PaSBench no_risk clips or non-event spans on VIABench
    events = gt["events"]
    non_startup_trig = inv.copy()
    if n > 0:
        non_startup_trig[0] = False

    fa_per_min = np.nan
    if gt["benchmark"] == "PaSBench-Video" and gt["risk_status"] == "no_risk":
        fa_per_min = (float(np.sum(non_startup_trig)) / dur_s) * 60.0 if dur_s > 0 else 0.0
    elif gt["benchmark"] == "VIABench":
        # Non-event background span (outside [t_start - 0.5, t_end + 0.5])
        in_ev = np.zeros(n, dtype=bool)
        for ev in events:
            in_ev |= (t_sec >= ev["t_start"] - 0.5) & (t_sec <= ev["t_end"] + 0.5)
        bkg_frames = int(np.sum(~in_ev))
        if bkg_frames >= 30:
            bkg_dur_min = (bkg_frames / max(1, n)) * (dur_s / 60.0)
            bkg_trigs = int(np.sum(non_startup_trig & (~in_ev)))
            fa_per_min = bkg_trigs / bkg_dur_min if bkg_dur_min > 0 else np.nan

    def _eval_mask(mask: np.ndarray, use_full_span: bool, horizon_s: float) -> Tuple[float, float, int]:
        if not events:
            return np.nan, np.nan, 0
        trig_times = t_sec[mask]
        hits = 0
        delays_ms = []
        valid_ev = 0
        for ev in events:
            ts = ev["t_start"]
            if ts <= 0.05:
                continue
            valid_ev += 1
            te = ev["t_end"] if use_full_span else (ts + horizon_s)
            if use_full_span:
                te = max(te, ts + horizon_s)
            in_win = trig_times[(trig_times >= ts - 1e-6) & (trig_times <= te + 1e-6)]
            if len(in_win) > 0:
                hits += 1
                delays_ms.append((float(in_win[0]) - ts) * 1000.0)
        if valid_ev == 0:
            return np.nan, np.nan, 0
        return (hits / valid_ev) * 100.0, (float(np.mean(delays_ms)) if delays_ms else np.nan), valid_ev

    g_rec6, g_del6, n_ev = _eval_mask(inv, use_full_span=False, horizon_s=w6_s)
    g_rec15, g_del15, _ = _eval_mask(inv, use_full_span=False, horizon_s=w15_s)
    g_rec_span, g_del_span, _ = _eval_mask(inv, use_full_span=True, horizon_s=w15_s)

    a_rec6, a_del6, _ = _eval_mask(acc, use_full_span=False, horizon_s=w6_s)
    a_rec15, a_del15, _ = _eval_mask(acc, use_full_span=False, horizon_s=w15_s)
    a_rec_span, a_del_span, _ = _eval_mask(acc, use_full_span=True, horizon_s=w15_s)

    return {
        "n_frames": n,
        "duration_s": dur_s,
        "n_events": n_ev,
        "n_req": n_req,
        "n_acc": n_acc,
        "n_drop": n_drop,
        "suppression_pct": supp_pct,
        "drop_rate_pct": drop_pct,
        "gpu_duty_pct": gpu_duty_pct,
        "fa_per_min": fa_per_min,
        "gate_recall_w6_pct": g_rec6,
        "gate_delay_w6_ms": g_del6,
        "gate_recall_w15_pct": g_rec15,
        "gate_delay_w15_ms": g_del15,
        "gate_recall_span_pct": g_rec_span,
        "gate_delay_span_ms": g_del_span,
        "acc_recall_w6_pct": a_rec6,
        "acc_delay_w6_ms": a_del6,
        "acc_recall_w15_pct": a_rec15,
        "acc_delay_w15_ms": a_del15,
        "acc_recall_span_pct": a_rec_span,
        "acc_delay_span_ms": a_del_span,
    }


def bootstrap_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> Tuple[float, float, float, float]:
    clean = vals[~np.isnan(vals)]
    if len(clean) == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean = float(np.mean(clean))
    sd = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    if len(clean) == 1:
        return mean, sd, mean, mean
    idx = rng.integers(0, len(clean), size=(n_boot, len(clean)))
    boot_means = np.mean(clean[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean, sd, float(lo), float(hi)


def eval_config_on_clips(clip_ids: List[str], caches: Dict, gts: Dict, runner_fn) -> pd.DataFrame:
    rows = []
    for cid in clip_ids:
        c = caches[cid]
        inv, acc = runner_fn(c, gts[cid])
        m = score_clip(inv, acc, c["t_sec"], gts[cid])
        m["clip_id"] = cid
        m["benchmark"] = gts[cid]["benchmark"]
        m["risk_status"] = gts[cid]["risk_status"]
        rows.append(m)
    return pd.DataFrame(rows)


def summarize_df(df: pd.DataFrame, rng: np.random.Generator) -> Dict:
    cols = [
        "suppression_pct", "gpu_duty_pct", "drop_rate_pct", "fa_per_min",
        "gate_recall_w6_pct", "gate_recall_w15_pct", "gate_recall_span_pct", "gate_delay_span_ms",
        "acc_recall_w6_pct", "acc_recall_w15_pct", "acc_recall_span_pct", "acc_delay_span_ms",
    ]
    out = {"n_clips": int(len(df))}
    for col in cols:
        m, sd, lo, hi = bootstrap_ci(df[col].to_numpy(dtype=float), rng)
        out[col] = {"mean": round(m, 3) if not np.isnan(m) else None,
                    "sd": round(sd, 3) if not np.isnan(sd) else None,
                    "ci95_lo": round(lo, 3) if not np.isnan(lo) else None,
                    "ci95_hi": round(hi, 3) if not np.isnan(hi) else None}
    return out


def main():
    t_start = time.time()
    rng = np.random.default_rng(BOOT_SEED)
    df_m = pd.read_csv(MANIFEST_PATH)
    gts = load_benchmark_ground_truth(df_m)

    with open(os.path.join(BASE_DIR, "configs", "splits.json"), "r", encoding="utf-8") as f:
        splits = json.load(f)
    tune_ids = sorted(splits["tuning"])
    test_ids = sorted(splits["test"])

    print(f"Loading {len(df_m)} clip feature caches into RAM (tune={len(tune_ids)}, test={len(test_ids)})...", flush=True)
    caches = {}
    for cid in tune_ids + test_ids:
        p = os.path.join(CACHE_DIR, f"{cid}.npz")
        with np.load(p) as z:
            caches[cid] = {k: z[k] for k in z.files}
    print(f"Loaded caches in {time.time() - t_start:.1f}s.", flush=True)

    # =========================================================================
    # PHASE 1: UNIFORM TUNING PROTOCOL ON TUNING SPLIT ONLY (N_grid = 8, single J)
    # Objective: J(c) = HarmonicMean(C_acc_span, S) - 0.25 * max(0, D_gpu - 70.0)
    # =========================================================================
    print(f"\n=== PHASE 1: UNIFORM 8-POINT TUNING ON SPLIT (n={len(tune_ids)}) ===", flush=True)
    tuning_logs = {}
    protocol_rows = []

    def _tune_grid(name: str, label: str, param_desc: str, grid_desc: str, grid: List[Dict], make_runner):
        assert len(grid) == 8, f"Expected equal grid budget N=8 for {name}, got {len(grid)}"
        best_cfg = None
        best_obj = -1e9
        hist = []
        for cfg in grid:
            df_t = eval_config_on_clips(tune_ids, caches, gts, make_runner(cfg))
            cov_acc = float(df_t["acc_recall_span_pct"].mean())
            cov_w15 = float(df_t["acc_recall_w15_pct"].mean())
            cov_gate15 = float(df_t["gate_recall_w15_pct"].mean())
            supp = float(df_t["suppression_pct"].mean())
            duty = float(df_t["gpu_duty_pct"].mean())
            fa = float(df_t[df_t["risk_status"] == "no_risk"]["fa_per_min"].mean())
            obj = (2.0 * cov_acc * supp / (cov_acc + supp + 1e-9)) - 0.25 * max(0.0, duty - 70.0)
            row = {
                **cfg,
                "acc_cov_span_pct": round(cov_acc, 2),
                "acc_cov_w15_pct": round(cov_w15, 2),
                "gate_cov_w15_pct": round(cov_gate15, 2),
                "suppression_pct": round(supp, 2),
                "gpu_duty_pct": round(duty, 2),
                "fa_no_risk_per_min": round(fa, 2),
                "objective": round(obj, 3),
            }
            hist.append(row)
            if obj > best_obj:
                best_obj = obj
                best_cfg = cfg
        tuning_logs[name] = hist
        protocol_rows.append({
            "Method": label,
            "Param_Spec": param_desc,
            "Grid_Size": len(grid),
            "Grid_Candidates": grid_desc,
            "Selected": json.dumps(best_cfg),
            "Best_J": round(best_obj, 2),
        })
        print(f"  Tuned {name:<24}: best={best_cfg} (J={best_obj:.2f})", flush=True)
        return best_cfg

    fd_grid = [{"tau": t} for t in [0.02, 0.03, 0.05, 0.08, 0.10, 0.12, 0.16, 0.22]]
    dh_grid = [{"tau": t} for t in [0.04, 0.08, 0.12, 0.15, 0.18, 0.22, 0.26, 0.32]]
    gl_grid = [{"tau": t} for t in [0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.22]]
    red_grid = (
        [{"feature": "edge", "tau": t} for t in [0.03, 0.08, 0.14, 0.20]]
        + [{"feature": "pixel", "tau": t} for t in [0.03, 0.06, 0.12, 0.18]]
    )
    vc_grid = [{"tau": t, "h_dedup": 6} for t in [0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.22]]
    end_grid = [{"tau": t, "eps": 7.0, "t_amb": 60, "t_act": 6, "t_cool": 6} for t in [0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34, 0.38]]
    sp_grid = [{"tau": t, "eps": 7.0, "t_amb": 60, "t_act": 6, "t_cool": 6} for t in [0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.34]]

    best_fd = _tune_grid(
        "framediff", "Naive Frame-Diff-style", "tau", "{0.02..0.22}", fd_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "framediff", c)))
    )
    best_fd_wd = _tune_grid(
        "framediff_wd", "Naive Frame-Diff-style + WD", "tau (+WD 60/6)", "{0.02..0.22}", fd_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "framediff", {**c, "adaptive_watchdog": True})))
    )
    best_dh = _tune_grid(
        "thresh_dhash", "1D Threshold dHash (eps=0)", "tau", "{0.04..0.32}", dh_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "thresh_dhash", c)))
    )
    best_dh_wd = _tune_grid(
        "thresh_dhash_wd", "1D Threshold dHash (eps=0) + WD", "tau (+WD 60/6)", "{0.04..0.32}", dh_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "thresh_dhash", {**c, "adaptive_watchdog": True})))
    )
    best_gl = _tune_grid(
        "glimpse", "Glimpse-style", "tau (1-in-flight)", "{0.01..0.22}", gl_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "glimpse", c)))
    )
    best_gl_wd = _tune_grid(
        "glimpse_wd", "Glimpse-style + WD", "tau (+WD 60/6)", "{0.01..0.22}", gl_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "glimpse", {**c, "adaptive_watchdog": True})))
    )
    best_red = _tune_grid(
        "reducto", "Reducto-style", "feature, tau", "edge{0.03..0.20}+pix{0.03..0.18}", red_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "reducto", c)))
    )
    best_red_wd = _tune_grid(
        "reducto_wd", "Reducto-style + WD", "feature, tau (+WD)", "edge{0.03..0.20}+pix{0.03..0.18}", red_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "reducto", {**c, "adaptive_watchdog": True})))
    )
    best_vc = _tune_grid(
        "visualclaw", "VisualClaw-style", "tau (h_dedup=6)", "{0.01..0.22}", vc_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "visualclaw", c)))
    )
    best_vc_wd = _tune_grid(
        "visualclaw_wd", "VisualClaw-style + WD", "tau (+WD 60/6)", "{0.01..0.22}", vc_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "visualclaw", {**c, "adaptive_watchdog": True})))
    )
    best_end = _tune_grid(
        "sightline_endurance", "SightLine Endurance (1D)", "tau (eps=7, +WD)", "{0.10..0.38}", end_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(
            simulate_sightline_on_cache(
                cache, threshold=c["tau"], eps=c["eps"],
                heartbeat_interval=c["t_amb"], t_ambient=c["t_amb"], t_active=c["t_act"],
                cooldown_interval=c["t_cool"], adaptive_watchdog=True,
                use_2d_hash=False, use_roi_motion=False,
            )[0]
        )),
    )
    best_sp = _tune_grid(
        "sightline_plus", "SightLine++ (2D+ROI)", "tau (eps=7, +WD)", "{0.10..0.34}", sp_grid,
        lambda c: (lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(
            simulate_sightline_on_cache(
                cache, threshold=c["tau"], eps=c["eps"],
                heartbeat_interval=c["t_amb"], t_ambient=c["t_amb"], t_active=c["t_act"],
                cooldown_interval=c["t_cool"], adaptive_watchdog=True,
                use_2d_hash=True, use_roi_motion=True, roi_grid=4,
            )[0]
        )),
    )

    tuned_params = {
        "seed": BOOT_SEED,
        "vlm_service_s": VLM_SERVICE_S,
        "grid_budget_per_method": 8,
        "tuning_objective": "J = (2 * C_acc_span * S) / (C_acc_span + S) - 0.25 * max(0, D_gpu - 70)",
        "framediff": best_fd,
        "framediff_wd": best_fd_wd,
        "thresh_dhash": best_dh,
        "thresh_dhash_wd": best_dh_wd,
        "glimpse": best_gl,
        "glimpse_wd": best_gl_wd,
        "reducto": best_red,
        "reducto_wd": best_red_wd,
        "visualclaw": best_vc,
        "visualclaw_wd": best_vc_wd,
        "endurance": best_end,
        "sightline_plus": best_sp,
    }
    os.makedirs(os.path.join(BASE_DIR, "results", "raw"), exist_ok=True)
    with open(os.path.join(BASE_DIR, "results", "processed", "tuned_params.json"), "w", encoding="utf-8") as f:
        json.dump(tuned_params, f, indent=2)
    with open(os.path.join(BASE_DIR, "results", "raw", "real_tuning_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(tuning_logs, f, indent=2)
    pd.DataFrame(protocol_rows).to_csv(
        os.path.join(BASE_DIR, "results", "processed", "tuning_protocol_summary.csv"), index=False
    )

    # =========================================================================
    # PHASE 2: HELD-OUT TEST EVALUATION (n=170 clips) — With & Without Watchdog
    # =========================================================================
    print(f"\n=== PHASE 2: HELD-OUT TEST BENCHMARK (n={len(test_ids)}) ===", flush=True)
    methods = [
        ("Continuous (30 fps)", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "continuous", {}))),
        ("Periodic (k=6)", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "periodic", {"stride": 6}))),
        ("Periodic (k=12)", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "periodic", {"stride": 12}))),
        ("1D Exact dHash (eps=0)", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "exact_dhash", {}))),
        (f"1D Thresh dHash (eps=0, {best_dh['tau']:.2f})", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "thresh_dhash", best_dh))),
        (f"1D Thresh dHash (eps=0, {best_dh_wd['tau']:.2f}) + WD", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "thresh_dhash", {**best_dh_wd, "adaptive_watchdog": True}))),
        (f"Naive Frame-Diff-style ({best_fd['tau']:.2f})", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "framediff", best_fd))),
        (f"Naive Frame-Diff-style ({best_fd_wd['tau']:.2f}) + WD", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "framediff", {**best_fd_wd, "adaptive_watchdog": True}))),
        (f"Glimpse-style ({best_gl['tau']:.2f})", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "glimpse", best_gl))),
        (f"Glimpse-style ({best_gl_wd['tau']:.2f}) + WD", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "glimpse", {**best_gl_wd, "adaptive_watchdog": True}))),
        (f"Reducto-style ({best_red['feature']}, {best_red['tau']:.2f})", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "reducto", best_red))),
        (f"Reducto-style ({best_red_wd['feature']}, {best_red_wd['tau']:.2f}) + WD", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "reducto", {**best_red_wd, "adaptive_watchdog": True}))),
        (f"VisualClaw-style ({best_vc['tau']:.2f})", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "visualclaw", best_vc))),
        (f"VisualClaw-style ({best_vc_wd['tau']:.2f}) + WD", lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(simulate_baseline_on_cache(cache, "visualclaw", {**best_vc_wd, "adaptive_watchdog": True}))),
        (
            f"SightLine Endurance (1D, {best_end['tau']:.2f})",
            lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(
                simulate_sightline_on_cache(
                    cache, threshold=best_end["tau"], eps=best_end["eps"],
                    heartbeat_interval=best_end["t_amb"], t_ambient=best_end["t_amb"],
                    t_active=best_end["t_act"], cooldown_interval=best_end["t_cool"],
                    adaptive_watchdog=True, use_2d_hash=False, use_roi_motion=False,
                )[0]
            ),
        ),
        (
            f"SightLine++ (2D+ROI, {best_sp['tau']:.2f})",
            lambda cache, gt: (lambda inv: (inv, apply_busy_skip(inv, cache["t_sec"])))(
                simulate_sightline_on_cache(
                    cache, threshold=best_sp["tau"], eps=best_sp["eps"],
                    heartbeat_interval=best_sp["t_amb"], t_ambient=best_sp["t_amb"],
                    t_active=best_sp["t_act"], cooldown_interval=best_sp["t_cool"],
                    adaptive_watchdog=True, use_2d_hash=True, use_roi_motion=True, roi_grid=4,
                )[0]
            ),
        ),
    ]

    all_per_clip = []
    summary_records = []
    summary_json = {}

    for mname, fn in methods:
        df_c = eval_config_on_clips(test_ids, caches, gts, fn)
        df_c["method"] = mname
        all_per_clip.append(df_c)

        s_all = summarize_df(df_c, rng)
        s_via = summarize_df(df_c[df_c["benchmark"] == "VIABench"], rng)
        s_pas_risk = summarize_df(df_c[(df_c["benchmark"] == "PaSBench-Video") & (df_c["risk_status"] == "risk")], rng)
        s_pas_norisk = summarize_df(df_c[(df_c["benchmark"] == "PaSBench-Video") & (df_c["risk_status"] == "no_risk")], rng)
        summary_json[mname] = {
            "overall_test": s_all,
            "viabench_test": s_via,
            "pasbench_risk_test": s_pas_risk,
            "pasbench_norisk_test": s_pas_norisk,
        }

        rec = {
            "Method": mname,
            "Supp_Pct_Mean": s_all["suppression_pct"]["mean"],
            "Supp_Pct_SD": s_all["suppression_pct"]["sd"],
            "Supp_CI95": f"[{s_all['suppression_pct']['ci95_lo']}, {s_all['suppression_pct']['ci95_hi']}]",
            "GPU_Duty_Mean": s_all["gpu_duty_pct"]["mean"],
            "Drop_Pct_Mean": s_all["drop_rate_pct"]["mean"],
            "VIA_AccW6_Cov": s_via["acc_recall_w6_pct"]["mean"],
            "VIA_GateW15_Cov": s_via["gate_recall_w15_pct"]["mean"],
            "VIA_AccW15_Cov": s_via["acc_recall_w15_pct"]["mean"],
            "VIA_AccSpan_Cov": s_via["acc_recall_span_pct"]["mean"],
            "PaS_GateW15_Cov": s_pas_risk["gate_recall_w15_pct"]["mean"],
            "PaS_AccSpan_Cov": s_pas_risk["acc_recall_span_pct"]["mean"],
            "PaS_Span_CI95": f"[{s_pas_risk['acc_recall_span_pct']['ci95_lo']}, {s_pas_risk['acc_recall_span_pct']['ci95_hi']}]",
            "PaS_FA_per_min": s_pas_norisk["fa_per_min"]["mean"],
            "VIA_Bkg_per_min": s_via["fa_per_min"]["mean"],
            "Acc_Delay_Span_ms": s_all["acc_delay_span_ms"]["mean"],
        }
        summary_records.append(rec)
        print(
            f"  {mname:<38} | Supp={rec['Supp_Pct_Mean']:5.1f}% | Duty={rec['GPU_Duty_Mean']:5.1f}% | Drop={rec['Drop_Pct_Mean']:5.1f}% | "
            f"VIA W15={rec['VIA_AccW15_Cov']:5.1f}% Span={rec['VIA_AccSpan_Cov']:5.1f}% | "
            f"PaS={rec['PaS_AccSpan_Cov']:5.1f}% | FA/m={rec['PaS_FA_per_min']:5.1f}",
            flush=True,
        )

    pd.concat(all_per_clip, ignore_index=True).to_csv(
        os.path.join(BASE_DIR, "results", "raw", "real_test_baselines_per_clip.csv"), index=False
    )
    pd.DataFrame(summary_records).to_csv(
        os.path.join(BASE_DIR, "results", "processed", "real_test_baselines_summary.csv"), index=False
    )
    with open(os.path.join(BASE_DIR, "results", "processed", "real_test_baselines_json.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    # =========================================================================
    # PHASE 3: 5-AXIS COMPONENT ABLATIONS ON HELD-OUT TEST SPLIT (SightLine++)
    # =========================================================================
    print(f"\n=== PHASE 3: REAL HELD-OUT TEST ABLATIONS (n={len(test_ids)}) ===", flush=True)
    base_tau = float(best_sp["tau"])
    base_eps = float(best_sp["eps"])

    ablation_specs = []
    # 1. Dead-zone eps sweep [0..15]
    for e in [0.0, 3.0, 7.0, 10.0, 15.0]:
        ablation_specs.append(("eps_sweep", f"eps={e:.0f}", dict(
            threshold=base_tau, eps=e, heartbeat_interval=60, t_ambient=60, t_active=6,
            cooldown_interval=6, adaptive_watchdog=True, use_2d_hash=True, use_roi_motion=True, roi_grid=4
        )))
    # 2. ROI grid size sweep
    for g in [1, 2, 4, 8]:
        ablation_specs.append(("roi_grid", f"grid={g}x{g}", dict(
            threshold=base_tau, eps=base_eps, heartbeat_interval=60, t_ambient=60, t_active=6,
            cooldown_interval=6, adaptive_watchdog=True, use_2d_hash=True, use_roi_motion=True, roi_grid=g
        )))
    # 3. Histogram term beta
    for b_w, lbl in [(0.0, "no_hist (beta=0)"), (0.20, "with_hist (beta=0.20)")]:
        a_w = 0.25 if b_w > 0 else 0.35
        g_w = 0.30 if b_w > 0 else 0.40
        ablation_specs.append(("histogram", lbl, dict(
            alpha=a_w, beta=b_w, gamma=g_w, delta=0.25,
            threshold=base_tau, eps=base_eps, heartbeat_interval=60, t_ambient=60, t_active=6,
            cooldown_interval=6, adaptive_watchdog=True, use_2d_hash=True, use_roi_motion=True, roi_grid=4
        )))
    # 4. Cooldown sweep (tested with hazard oracle feedback on invoked frames to expose causal latch effect)
    for tc in [0, 6]:
        ablation_specs.append(("cooldown_oracle", f"T_cool={tc}", dict(
            threshold=base_tau, eps=base_eps, heartbeat_interval=60, t_ambient=60, t_active=6,
            cooldown_interval=tc, adaptive_watchdog=True, use_2d_hash=True, use_roi_motion=True, roi_grid=4,
            use_hazard_oracle=True,
        )))
    # 5. Watchdog sweep
    for wd_lbl, awd, hb, ta, tact in [
        ("watchdog_off", False, None, None, 6),
        ("static_T60", False, 60, 60, 60),
        ("static_T15", False, 15, 15, 15),
        ("static_T6", False, 6, 6, 6),
        ("adaptive_60_6", True, 60, 60, 6),
    ]:
        ablation_specs.append(("watchdog", wd_lbl, dict(
            threshold=base_tau, eps=base_eps, heartbeat_interval=hb, t_ambient=ta, t_active=tact,
            cooldown_interval=6, adaptive_watchdog=awd, use_2d_hash=True, use_roi_motion=True, roi_grid=4
        )))

    abl_per_clip = []
    abl_summary = []
    for axis, variant, kw in ablation_specs:
        kw_copy = dict(kw)
        use_oracle = kw_copy.pop("use_hazard_oracle", False)

        def _make_abl_fn(params=kw_copy, oracle_flag=use_oracle):
            def _fn(cache, gt):
                oracle_arr = None
                if oracle_flag and gt["events"]:
                    ts = cache["t_sec"]
                    oracle_arr = np.zeros(len(ts), dtype=bool)
                    for ev in gt["events"]:
                        oracle_arr |= (ts >= ev["t_start"]) & (ts <= ev["t_end"])
                inv, _ = simulate_sightline_on_cache(cache, hazard_oracle_per_frame=oracle_arr, **params)
                return inv, apply_busy_skip(inv, cache["t_sec"])
            return _fn

        df_a = eval_config_on_clips(test_ids, caches, gts, _make_abl_fn())
        df_a["axis"] = axis
        df_a["variant"] = variant
        abl_per_clip.append(df_a)
        sa = summarize_df(df_a, rng)
        sv = summarize_df(df_a[df_a["benchmark"] == "VIABench"], rng)
        sp = summarize_df(df_a[(df_a["benchmark"] == "PaSBench-Video") & (df_a["risk_status"] == "risk")], rng)
        sp_nr = summarize_df(df_a[(df_a["benchmark"] == "PaSBench-Video") & (df_a["risk_status"] == "no_risk")], rng)
        abl_summary.append({
            "axis": axis,
            "variant": variant,
            "supp_mean": sa["suppression_pct"]["mean"],
            "supp_sd": sa["suppression_pct"]["sd"],
            "duty_mean": sa["gpu_duty_pct"]["mean"],
            "drop_mean": sa["drop_rate_pct"]["mean"],
            "via_acc_w15": sv["acc_recall_w15_pct"]["mean"],
            "via_acc_span": sv["acc_recall_span_pct"]["mean"],
            "pas_acc_span": sp["acc_recall_span_pct"]["mean"],
            "pas_fa_min": sp_nr["fa_per_min"]["mean"],
            "delay_ms": sa["acc_delay_span_ms"]["mean"],
        })
        print(f"  [{axis:<15}] {variant:<22} | Supp={sa['suppression_pct']['mean']:5.1f}% | Duty={sa['gpu_duty_pct']['mean']:5.1f}% | VIA W15={sv['acc_recall_w15_pct']['mean']:5.1f}% | PaS={sp['acc_recall_span_pct']['mean']:5.1f}% | FA/m={sp_nr['fa_per_min']['mean']:5.1f}", flush=True)

    pd.concat(abl_per_clip, ignore_index=True).to_csv(
        os.path.join(BASE_DIR, "results", "raw", "real_test_ablations_per_clip.csv"), index=False
    )
    pd.DataFrame(abl_summary).to_csv(
        os.path.join(BASE_DIR, "results", "processed", "real_test_ablations_summary.csv"), index=False
    )
    print(f"\nCompleted full Tuning + Held-Out Test Evaluation + Ablations in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
