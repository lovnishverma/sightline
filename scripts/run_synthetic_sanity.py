"""
Appendix Synthetic Sanity Benchmark & Inconsistency Reconciliation (Scenarios A-E, 10 seeds).

Specifically reconciles:
  - Fixed-phase Scenario C SightLine++ suppression (15.0/200 = 92.5%, single onset t=130)
    vs. 15-phase-averaged Scenario C SightLine++ suppression (onset t in [130..144], mean suppression).
  - Scenario D sign-preserving step statistics (Welch t, df, p, 95% CI, and TOST equivalence rejection).
  - Clean table of all 5 synthetic sanity scenarios over 10 seeds (42..909) with ddof=1.

Outputs:
  results/raw/synthetic_sanity_raw.json
  results/processed/synthetic_sanity_summary.csv
  results/processed/scenario_d_stats.json
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.vision.priority_gate import PrioritySceneGate
from experiments.evaluate_gate import generate_scenarios, compute_metrics

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_RAW = os.path.join(BASE_DIR, "results", "raw", "synthetic_sanity_raw.json")
OUT_CSV = os.path.join(BASE_DIR, "results", "processed", "synthetic_sanity_summary.csv")
OUT_STATS = os.path.join(BASE_DIR, "results", "processed", "scenario_d_stats.json")

SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]


def run_gate_on_frames(frames, labels, **gate_kw):
    g = PrioritySceneGate(**gate_kw)
    inv = []
    for f, lbl in zip(frames, labels):
        trig, _, _ = g.evaluate_change(f, detection_labels=lbl)
        inv.append(trig)
    return inv


def main():
    t0 = time.time()
    print("Generating synthetic sanity scenarios (10 seeds)...", flush=True)
    # Generate frames directly WITHOUT running evaluate_gate.py's slow precompute_frame_features
    from PIL import Image
    all_data = []
    for s in SEEDS:
        np.random.seed(s)
        base_a = np.zeros((120, 160, 3), dtype=np.float32)
        base_a[20:100, 30:130] = [180, 140, 100]
        base_a[30:60, 40:70] = [80, 120, 160]
        frames_a = [Image.fromarray(np.clip(base_a + np.random.normal(0, 3.5, base_a.shape), 0, 255).astype(np.uint8)) for _ in range(200)]

        bg_b = np.zeros((120, 400, 3), dtype=np.uint8)
        for x in range(0, 400, 20):
            bg_b[:, x:x+10] = [100, 150, 200]
        frames_b = []
        for i in range(200):
            shift = (i * 2) % 240
            crop = bg_b[:, shift:shift+160].copy()
            if i in [50, 100, 150]:
                crop = (crop + 130) % 256
            frames_b.append(Image.fromarray(np.clip(crop.astype(np.float32) + np.random.normal(0, 3.5, crop.shape), 0, 255).astype(np.uint8)))

        frames_c, labels_c = [], []
        rr, cc = np.ogrid[:120, :160]
        for i in range(200):
            img = base_a.copy()
            lbls = []
            if i >= 130:
                x_pos = int(10 + (i - 130) * 1.8)
                mask = (rr - 60) ** 2 + (cc - x_pos) ** 2 <= 28 ** 2
                img[mask] = [230, 30, 30]
                lbls = ["car"]
            frames_c.append(Image.fromarray(np.clip(img + np.random.normal(0, 3.5, img.shape), 0, 255).astype(np.uint8)))
            labels_c.append(lbls)

        frames_d = []
        for i in range(200):
            img = np.full((120, 160, 3), 245, dtype=np.uint8)
            block_idx = (i // 4) % 5
            for b in range(5):
                val = 20 if b == block_idx else 90
                img[15 + b * 20 : 25 + b * 20, 20:140] = val
            frames_d.append(Image.fromarray(np.clip(img.astype(np.float32) + np.random.normal(0, 3.5, img.shape), 0, 255).astype(np.uint8)))

        frames_e = []
        for i in range(200):
            factor = 1.0 - 0.5 * (i / 200.0) if i < 160 else 1.8
            img = np.clip(base_a * factor, 0, 255)
            frames_e.append(Image.fromarray(np.clip(img + np.random.normal(0, 3.5, img.shape), 0, 255).astype(np.uint8)))

        all_data.append({
            "Scenario A (Static + Noise)": {"frames": frames_a, "gt": [0], "labels": [[] for _ in range(200)]},
            "Scenario B (Ambulatory Drift)": {"frames": frames_b, "gt": [0, 50, 100, 150], "labels": [[] for _ in range(200)]},
            "Scenario C (Hazard Onset & Tracking)": {"frames": frames_c, "gt": [0, 130], "labels": labels_c},
            "Scenario D (Text-Dense Inspection)": {"frames": frames_d, "gt": [0] + list(range(4, 200, 4)), "labels": [[] for _ in range(200)]},
            "Scenario E (Dynamic Illumination)": {"frames": frames_e, "gt": [0, 160], "labels": [[] for _ in range(200)]},
        })
    print(f"Generated 10-seed scenarios in {time.time()-t0:.1f}s.", flush=True)

    # 1. Fixed-phase Scenario C vs 15-phase-averaged Scenario C reconciliation
    fixed_c_invs, fixed_c_rec, fixed_c_del = [], [], []
    phase_c_invs, phase_c_rec, phase_c_del = [], [], []

    sp_kw = dict(
        alpha=0.25, beta=0.20, gamma=0.30, delta=0.25,
        threshold=0.18, heartbeat_interval=60, cooldown_interval=6,
        eps=7.0, adaptive_watchdog=True, t_ambient=60, t_active=6,
        use_2d_hash=True, use_roi_motion=True, roi_grid=4,
    )

    for p_data in all_data:
        sc_c = p_data["Scenario C (Hazard Onset & Tracking)"]
        inv = run_gate_on_frames(sc_c["frames"], sc_c["labels"], **sp_kw)
        m = compute_metrics(inv, [130], 200)
        fixed_c_invs.append(m["n_inv"])
        fixed_c_rec.append(m["event_recall_pct"])
        fixed_c_del.append(m["mean_delay_frames"])

    # Phase-averaged across 15 onset phases t_onset in 130..144 on seed 42
    # Shift dynamic car onset to t_onset and evaluate W=6 recall + full-sequence suppression
    rng = np.random.default_rng(42)
    from PIL import Image
    base_a = np.zeros((120, 160, 3), dtype=np.float32)
    base_a[20:100, 30:130] = [180, 140, 100]
    base_a[30:60, 40:70] = [80, 120, 160]
    rr, cc = np.ogrid[:120, :160]
    for onset in range(130, 145):
        frames_p, labels_p = [], []
        np.random.seed(42)
        for i in range(200):
            img = base_a.copy()
            lbls = []
            if i >= onset:
                x_pos = int(10 + (i - onset) * 1.8)
                mask = (rr - 60) ** 2 + (cc - x_pos) ** 2 <= 28 ** 2
                img[mask] = [230, 30, 30]
                lbls = ["car"]
            frames_p.append(Image.fromarray(np.clip(img + np.random.normal(0, 3.5, img.shape), 0, 255).astype(np.uint8)))
            labels_p.append(lbls)
        inv_p = run_gate_on_frames(frames_p, labels_p, **sp_kw)
        mp = compute_metrics(inv_p, [onset], 200)
        phase_c_invs.append(mp["n_inv"])
        phase_c_rec.append(mp["event_recall_pct"])
        phase_c_del.append(mp["mean_delay_frames"])

    # 2. Synthetic Scenarios A-E summary for key configs (all computed directly via PrioritySceneGate)
    configs = [
        ("Continuous (30 fps)", "continuous", {}),
        ("Periodic (k=6)", "periodic_6", {}),
        ("Periodic (k=12)", "periodic_12", {}),
        ("Exact dHash (eps=0)", "exact_dhash", {}),
        ("SightLine Default (1D, tau=0.18, eps=7)", "gate", dict(
            alpha=0.25, beta=0.20, gamma=0.30, delta=0.25, threshold=0.18,
            heartbeat_interval=None, cooldown_interval=6, eps=7.0,
            use_2d_hash=False, use_roi_motion=False
        )),
        ("SightLine Adaptive (T=60/6, 1D, eps=7)", "gate", dict(
            alpha=0.25, beta=0.20, gamma=0.30, delta=0.25, threshold=0.18,
            heartbeat_interval=60, t_ambient=60, t_active=6, cooldown_interval=6, eps=7.0,
            adaptive_watchdog=True, use_2d_hash=False, use_roi_motion=False
        )),
        ("SightLine++ (2D + ROI + Adaptive 60/6)", "gate", sp_kw),
    ]

    scen_names = [
        "Scenario A (Static + Noise)",
        "Scenario B (Ambulatory Drift)",
        "Scenario C (Hazard Onset & Tracking)",
        "Scenario D (Text-Dense Inspection)",
        "Scenario E (Dynamic Illumination)",
    ]

    summary_rows = []
    for cname, mode, kw in configs:
        for sname in scen_names:
            invs, supps, recs, dels = [], [], [], []
            for p_data in all_data:
                sc = p_data[sname]
                frames, gt, lbls = sc["frames"], sc["gt"], sc["labels"]
                dyn_gt = [g for g in gt if g > 0]
                if mode == "continuous":
                    inv = [True] * 200
                elif mode == "periodic_6":
                    inv = [(i % 6 == 0) for i in range(200)]
                elif mode == "periodic_12":
                    inv = [(i % 12 == 0) for i in range(200)]
                elif mode == "exact_dhash":
                    g_eh = PrioritySceneGate(alpha=1.0, beta=0.0, gamma=0.0, delta=0.0, threshold=1e-6, heartbeat_interval=None, eps=0.0)
                    inv = [g_eh.evaluate_change(f)[0] for f in frames]
                else:
                    inv = run_gate_on_frames(frames, lbls, **kw)
                m = compute_metrics(inv, dyn_gt if dyn_gt else gt, 200)
                invs.append(m["n_inv"])
                supps.append(m["suppression_pct"])
                recs.append(m["event_recall_pct"])
                if m["event_recall_pct"] > 0:
                    dels.append(m["mean_delay_frames"])
            summary_rows.append({
                "Configuration": cname,
                "Scenario": sname,
                "Inv_Mean": round(float(np.mean(invs)), 2),
                "Inv_SD": round(float(np.std(invs, ddof=1)), 2),
                "Supp_Pct": round(float(np.mean(supps)), 2),
                "Dyn_Recall_Pct": round(float(np.mean(recs)), 2),
                "Mean_Delay_Frames": round(float(np.mean(dels)), 2) if dels else None,
            })

    # 3. Scenario D step-vs-frozen statistical comparison (ddof=1)
    from PIL import Image as PILImage
    d_step_rec, d_froz_rec, d_step_inv, d_froz_inv, d_blank_inv, d_eps7_inv, d_eps7_rec = [], [], [], [], [], [], []
    doc_kw0 = dict(alpha=0.40, beta=0.45, gamma=0.10, delta=0.05, threshold=0.10, heartbeat_interval=None, cooldown_interval=0, eps=0.0)
    doc_kw7 = dict(alpha=0.40, beta=0.45, gamma=0.10, delta=0.05, threshold=0.10, heartbeat_interval=None, cooldown_interval=0, eps=7.0)
    gt_d_dyn = [i for i in range(4, 200, 4)]

    for s_idx, seed in enumerate(SEEDS):
        sc_d = all_data[s_idx]["Scenario D (Text-Dense Inspection)"]
        inv_s0 = run_gate_on_frames(sc_d["frames"], sc_d["labels"], **doc_kw0)
        ms0 = compute_metrics(inv_s0, gt_d_dyn, 200)
        d_step_inv.append(ms0["n_inv"])
        d_step_rec.append(ms0["event_recall_pct"])

        # Frozen step=0 control with same noise sigma=3.5
        rng_f = np.random.default_rng(seed + 1000)
        froz_frames = []
        base_f = np.full((120, 160, 3), 245, dtype=np.uint8)
        for b in range(5):
            val = 20 if b == 0 else 90
            base_f[15 + b * 20 : 25 + b * 20, 20:140] = val
        for _ in range(200):
            froz_frames.append(PILImage.fromarray(np.clip(base_f.astype(np.float32) + rng_f.normal(0, 3.5, base_f.shape), 0, 255).astype(np.uint8)))
        inv_f0 = run_gate_on_frames(froz_frames, [[] for _ in range(200)], **doc_kw0)
        mf0 = compute_metrics(inv_f0, gt_d_dyn, 200)
        d_froz_inv.append(mf0["n_inv"])
        d_froz_rec.append(mf0["event_recall_pct"])

        # Blank page + noise sigma=3.5
        rng_b = np.random.default_rng(seed + 2000)
        blank_frames = [
            PILImage.fromarray(np.clip(245.0 + rng_b.normal(0, 3.5, (120, 160, 3)), 0, 255).astype(np.uint8))
            for _ in range(200)
        ]
        inv_b0 = run_gate_on_frames(blank_frames, [[] for _ in range(200)], **doc_kw0)
        d_blank_inv.append(sum(inv_b0))

        # Active step with eps=7.0
        inv_s7 = run_gate_on_frames(sc_d["frames"], sc_d["labels"], **doc_kw7)
        ms7 = compute_metrics(inv_s7, gt_d_dyn, 200)
        d_eps7_inv.append(ms7["n_inv"])
        d_eps7_rec.append(ms7["event_recall_pct"])

    t_inv = stats.ttest_ind(d_step_inv, d_froz_inv, equal_var=False)
    i1, i2 = np.array(d_step_inv, dtype=float), np.array(d_froz_inv, dtype=float)
    vi1, vi2 = np.var(i1, ddof=1), np.var(i2, ddof=1)
    sei = np.sqrt(vi1 / len(i1) + vi2 / len(i2))
    df_wi = ((vi1 / len(i1) + vi2 / len(i2)) ** 2) / (((vi1 / len(i1)) ** 2) / (len(i1) - 1) + ((vi2 / len(i2)) ** 2) / (len(i2) - 1))
    diff_mi = float(np.mean(i1) - np.mean(i2))
    ci_ti = stats.t.ppf(0.975, df_wi) * sei

    t_res = stats.ttest_ind(d_step_rec, d_froz_rec, equal_var=False)
    a1, a2 = np.array(d_step_rec), np.array(d_froz_rec)
    v1, v2 = np.var(a1, ddof=1), np.var(a2, ddof=1)
    n1, n2 = len(a1), len(a2)
    se = np.sqrt(v1 / n1 + v2 / n2)
    df_w = ((v1 / n1 + v2 / n2) ** 2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1))
    diff_m = float(np.mean(a1) - np.mean(a2))
    ci_t = stats.t.ppf(0.975, df_w) * se
    # TOST at Delta = +-10%
    delta = 10.0
    p_low = 1.0 - stats.t.cdf((diff_m - (-delta)) / se, df_w)
    p_upp = stats.t.cdf((diff_m - delta) / se, df_w)
    p_tost = float(max(p_low, p_upp))

    scen_d_stats = {
        "n_seeds": len(SEEDS),
        "step_eps0": {"inv_mean": round(float(np.mean(d_step_inv)), 2), "inv_sd": round(float(np.std(d_step_inv, ddof=1)), 2),
                      "rec_mean": round(float(np.mean(d_step_rec)), 2), "rec_sd": round(float(np.std(d_step_rec, ddof=1)), 2)},
        "frozen_eps0": {"inv_mean": round(float(np.mean(d_froz_inv)), 2), "inv_sd": round(float(np.std(d_froz_inv, ddof=1)), 2),
                        "rec_mean": round(float(np.mean(d_froz_rec)), 2), "rec_sd": round(float(np.std(d_froz_rec, ddof=1)), 2)},
        "blank_eps0": {"inv_mean": round(float(np.mean(d_blank_inv)), 2), "inv_sd": round(float(np.std(d_blank_inv, ddof=1)), 2)},
        "step_eps7": {"inv_mean": round(float(np.mean(d_eps7_inv)), 2), "inv_sd": round(float(np.std(d_eps7_inv, ddof=1)), 2),
                      "rec_mean": round(float(np.mean(d_eps7_rec)), 2), "rec_sd": round(float(np.std(d_eps7_rec, ddof=1)), 2)},
        "welch_t": round(float(t_res.statistic), 3),
        "welch_df": round(float(df_w), 2),
        "welch_p": float(t_res.pvalue),
        "diff_pct": round(diff_m, 2),
        "ci95_lo": round(diff_m - ci_t, 2),
        "ci95_hi": round(diff_m + ci_t, 2),
        "tost_delta_pct": delta,
        "tost_p": round(p_tost, 4),
        "inv_welch_t": round(float(t_inv.statistic), 3),
        "inv_welch_df": round(float(df_wi), 2),
        "inv_welch_p": float(t_inv.pvalue),
        "inv_diff": round(diff_mi, 2),
        "inv_ci95_lo": round(diff_mi - ci_ti, 2),
        "inv_ci95_hi": round(diff_mi + ci_ti, 2),
        "reconciliation_scen_c": {
            "fixed_onset_t130_inv_mean": round(float(np.mean(fixed_c_invs)), 2),
            "fixed_onset_t130_supp_pct": round((1.0 - float(np.mean(fixed_c_invs)) / 200.0) * 100.0, 2),
            "fixed_onset_t130_recall_pct": round(float(np.mean(fixed_c_rec)), 2),
            "phase_avg_15phases_inv_mean": round(float(np.mean(phase_c_invs)), 2),
            "phase_avg_15phases_supp_pct": round((1.0 - float(np.mean(phase_c_invs)) / 200.0) * 100.0, 2),
            "phase_avg_15phases_recall_pct": round(float(np.mean(phase_c_rec)), 2),
        },
    }

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(OUT_CSV, index=False)
    with open(OUT_RAW, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)
    with open(OUT_STATS, "w", encoding="utf-8") as f:
        json.dump(scen_d_stats, f, indent=2)

    print("Scenario C Reconciliation:", scen_d_stats["reconciliation_scen_c"])
    print("Scenario D Stats:", {k: v for k, v in scen_d_stats.items() if k != "reconciliation_scen_c"})
    print(f"Done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
