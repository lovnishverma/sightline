"""
Generate all publication figures for the revised SightLine LNCS manuscript directly
from verified logs in results/ and submission_package/figures/.

Outputs (300 DPI PDF/PNG under submission_package/figures/):
  1. fig_architecture_lncs.pdf / .png - Clean reference-anchored pipeline & busy-skip flow
  2. fig_pareto_real.pdf / .png       - Held-out test Accepted-Pass Coverage vs. Suppression / Modeled Occupancy
  3. fig_ablations_real.pdf / .png    - Multi-panel real-data ablations (eps, ROI grid, watchdog)
  4. fig_scheduler_live.pdf / .png    - Live RTX 2050 Florence-2 busy-skip scheduler results
  5. fig_camera_eps.pdf / .png        - Host webcam stationary capture vs. dead-zone curve
"""

import json
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES_PROC = os.path.join(BASE_DIR, "results", "processed")
RES_RAW = os.path.join(BASE_DIR, "results", "raw")
OUT_DIR = os.path.join(BASE_DIR, "submission_package", "figures")

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "figure.dpi": 300,
})


def save_both(fig, stem: str):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _short_label(mname: str) -> str:
    if "Continuous" in mname:
        return "Continuous"
    if "Periodic (k=6)" in mname:
        return "Periodic (k=6)"
    if "Periodic (k=12)" in mname:
        return "Periodic (k=12)"
    if "Exact dHash" in mname:
        return "1D Exact dHash"
    if "Thresh dHash" in mname:
        base = "1D Thresh dHash"
    elif "Frame-Diff" in mname:
        base = "Frame-Diff-style"
    elif "Glimpse" in mname:
        base = "Glimpse-style"
    elif "Reducto" in mname:
        base = "Reducto-style"
    elif "VisualClaw" in mname:
        base = "VisualClaw-style"
    elif "Endurance" in mname:
        if "Open-Loop" in mname:
            return "SL Endurance Open-Loop"
        if "Closed-Loop" in mname:
            return "SL Endurance Closed-Loop"
        return "SightLine End. (1D)"
    elif "SightLine++" in mname:
        return "SightLine++ (Closed)" if "Closed" in mname else "SightLine++ (2D+ROI)"
    else:
        base = mname
    return f"{base} + WD" if "+ WD" in mname else base


def make_architecture():
    fig, ax = plt.subplots(figsize=(10.6, 3.45), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, txt, tc="#111827", fs=8.3, bold=True):
        p = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.014,rounding_size=0.024",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=fs, color=tc, fontweight=("bold" if bold else "normal"), linespacing=1.24)

    box(0.012, 0.55, 0.205, 0.34, "#e0f2fe", "#0284c7",
        "Video ($\\leq$30 fps)\nUSB Cam ~27.0 ms\n1080p cv2 Res: 1.31 ms\n$I_t$ vs. Anchor $I_{t_p}$", fs=7.9)
    box(0.252, 0.55, 0.265, 0.34, "#dcfce7", "#15803d",
        "SightLine CPU Gate (1.35 ms)\n2D dHash ($\\varepsilon$) + Hist + ROI\nWatchdog $T_{\\max}$ & Cooldown\nAnchor $I_{t_p} \\leftarrow I_t$ on $D_t=1$", fs=7.9)
    box(0.595, 0.55, 0.165, 0.34, "#fef3c7", "#d97706",
        "Single-Worker\nBusy-Skip Gate\n(Drop if Busy)", fs=8.3)
    box(0.798, 0.55, 0.190, 0.34, "#ffedd5", "#c2410c",
        "Florence-2 FP16\nRTX 2050 Worker\n(445–531 ms live;\n380 ms replay model)", fs=7.8)

    box(0.252, 0.06, 0.265, 0.31, "#fce7f3", "#be185d",
        "Priority Audio Queue\nHeap 0.401 ms + SAPI5 261.6 ms\n(Playback Unmeasured)", fs=7.9)
    box(0.640, 0.06, 0.348, 0.31, "#ede9fe", "#6d28d9",
        "Accepted Output & Hazard State\nUpdate $z_t\\in\\{0,1\\}$ on $N_{\\mathrm{acc}}$ Only\nFeed AudioQueue & Reset $c_{\\mathrm{alert}}$", fs=8.1)

    ax.annotate("", xy=(0.240, 0.72), xytext=(0.222, 0.72),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.4", color="#0284c7", lw=1.8))
    ax.annotate("", xy=(0.582, 0.72), xytext=(0.525, 0.72),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.4", color="#15803d", lw=1.8))
    ax.text(0.553, 0.76, "$N_{\\mathrm{req}}$", ha="center", va="bottom", fontsize=8.4, color="#15803d", fontweight="bold")
    ax.annotate("", xy=(0.785, 0.72), xytext=(0.768, 0.72),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.4", color="#d97706", lw=1.8))
    ax.annotate("", xy=(0.677, 0.40), xytext=(0.677, 0.535),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", color="#b91c1c", lw=1.4, ls="--"))
    ax.text(0.662, 0.465, "$N_{\\mathrm{drop}}$ (Busy)", ha="right", va="center", fontsize=8.0, color="#b91c1c", fontweight="bold")
    ax.annotate("", xy=(0.893, 0.388), xytext=(0.893, 0.535),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.4", color="#c2410c", lw=1.8))
    ax.text(0.908, 0.465, "$N_{\\mathrm{acc}}$", ha="left", va="center", fontsize=8.4, color="#c2410c", fontweight="bold")
    ax.annotate("", xy=(0.528, 0.215), xytext=(0.625, 0.215),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.4", color="#6d28d9", lw=1.8))
    ax.text(0.576, 0.248, "VLM Out", ha="center", va="bottom", fontsize=7.6, color="#6d28d9", fontweight="bold")
    ax.plot([0.893, 0.893, 0.385, 0.385], [0.905, 0.96, 0.96, 0.905], ls="--", color="#6d28d9", lw=1.5)
    ax.annotate("", xy=(0.385, 0.902), xytext=(0.385, 0.925),
                arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.38", color="#6d28d9", lw=1.5))
    ax.text(0.640, 0.966, "Async Causal Feedback $z_t$ (on $N_{\\mathrm{acc}}$ Only)", ha="center", va="bottom",
            fontsize=8.2, color="#6d28d9", fontweight="bold")

    save_both(fig, "fig_architecture_lncs")


def make_pareto_real():
    jpath = os.path.join(RES_PROC, "real_test_baselines_json.json")
    if not os.path.exists(jpath):
        return
    with open(jpath, "r", encoding="utf-8") as f:
        data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300)
    family_colors = {
        "Continuous": "#4b5563",
        "Periodic": "#0891b2",
        "Exact dHash": "#7c3aed",
        "Thresh dHash": "#9333ea",
        "Frame-Diff": "#d97706",
        "Glimpse": "#16a34a",
        "Reducto": "#ea580c",
        "VisualClaw": "#dc2626",
        "Endurance": "#2563eb",
        "SightLine++": "#1d4ed8",
    }

    for mname, vals in data.items():
        short = _short_label(mname)
        col = "#374151"
        for k, c in family_colors.items():
            if k in mname:
                col = c
                break
        is_no_wd = any(b in mname for b in ["Thresh dHash", "Frame-Diff", "Glimpse", "Reducto", "VisualClaw"]) and "+ WD" not in mname
        mk = "P" if "SightLine++" in mname else ("s" if "Endurance" in mname else ("D" if "+ WD" in mname else "o"))
        mfc = "none" if is_no_wd else col

        sx = vals["viabench_test"]["suppression_pct"]["mean"]
        sy = vals["viabench_test"]["acc_recall_w15_pct"]["mean"]
        sx_err = [[max(0.0, sx - vals["viabench_test"]["suppression_pct"]["ci95_lo"])],
                  [max(0.0, vals["viabench_test"]["suppression_pct"]["ci95_hi"] - sx)]]
        sy_err = [[max(0.0, sy - vals["viabench_test"]["acc_recall_w15_pct"]["ci95_lo"])],
                  [max(0.0, vals["viabench_test"]["acc_recall_w15_pct"]["ci95_hi"] - sy)]]
        ax1.errorbar(sx, sy, xerr=sx_err, yerr=sy_err, fmt=mk, color=col, markerfacecolor=mfc,
                     markersize=6.8 if "SightLine" in mname or "Glimpse" in mname else 5.2,
                     capsize=2.2, lw=0.95, label=short)

        gx = vals["overall_test"]["gpu_duty_pct"]["mean"]
        py = vals["pasbench_risk_test"]["acc_recall_span_pct"]["mean"]
        gx_err = [[max(0.0, gx - vals["overall_test"]["gpu_duty_pct"]["ci95_lo"])],
                  [max(0.0, vals["overall_test"]["gpu_duty_pct"]["ci95_hi"] - gx)]]
        py_err = [[max(0.0, py - vals["pasbench_risk_test"]["acc_recall_span_pct"]["ci95_lo"])],
                  [max(0.0, vals["pasbench_risk_test"]["acc_recall_span_pct"]["ci95_hi"] - py)]]
        ax2.errorbar(gx, py, xerr=gx_err, yerr=py_err, fmt=mk, color=col, markerfacecolor=mfc,
                     markersize=6.8 if "SightLine" in mname or "Glimpse" in mname else 5.2,
                     capsize=2.2, lw=0.95, label=short)

    ax1.set_xlabel("Frame Suppression Rate on VIABench (%)")
    ax1.set_ylabel("VIABench $W=15$ Accepted-Pass Coverage (%)")
    ax1.set_title("(a) VIABench Test ($n=29$ clips; 28 w/ events, 95% Boot. CI)")
    ax1.set_xlim(-5, 102)
    ax1.set_ylim(72, 102.0)
    ax1.grid(True, ls="--", alpha=0.45)

    ax2.set_xlabel("Modeled Single-Worker Occupancy ($t_{\\mathrm{vlm}}=380$ ms, %)")
    ax2.set_ylabel("PaSBench $[r, a]$ Accepted-Pass Coverage (%)")
    ax2.set_title("(b) Modeled Occupancy vs. Accepted-Pass Coverage")
    ax2.set_xlim(15, 102)
    ax2.set_ylim(66, 102.5)
    ax2.grid(True, ls="--", alpha=0.45)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02),
               ncol=4, frameon=True, fontsize=6.8)
    plt.tight_layout()
    save_both(fig, "fig_pareto_real")


def make_ablations_real():
    cpath = os.path.join(RES_PROC, "real_test_ablations_summary.csv")
    if not os.path.exists(cpath):
        return
    df = pd.read_csv(cpath)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), dpi=300)

    sub1 = df[df["axis"] == "eps_sweep"].copy()
    sub1["eps"] = sub1["variant"].str.replace("eps=", "").astype(float)
    axes[0].plot(sub1["eps"], sub1["supp_mean"], "o-", color="#15803d", label="Suppression (%)")
    axes[0].plot(sub1["eps"], sub1["pas_acc_span"], "s--", color="#0284c7", label="PaS [r,a] Acc. Cov.")
    axes[0].plot(sub1["eps"], sub1["via_acc_w15"], "^:", color="#c2410c", label="VIA W15 Acc. Cov.")
    axes[0].set_xlabel(r"Dead-Zone $\varepsilon$ (DN)")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_ylim(86.0, 102.0)
    axes[0].set_title(r"(a) Dead-Zone Sweep ($\varepsilon \in [0, 15]$)")
    axes[0].grid(True, ls="--", alpha=0.45)
    axes[0].legend(fontsize=6.6, loc="center right")

    sub2 = df[df["axis"] == "roi_grid"].copy()
    x2 = np.arange(len(sub2))
    axes[1].bar(x2 - 0.18, sub2["supp_mean"], 0.35, color="#15803d", label="Suppression (%)")
    axes[1].bar(x2 + 0.18, sub2["via_acc_w15"], 0.35, color="#0284c7", label="VIA W15 Acc. Cov.")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(sub2["variant"].str.replace("grid=", ""))
    axes[1].set_xlabel("ROI Pooling Grid")
    axes[1].set_ylim(0, 114)
    axes[1].set_title("(b) ROI Spatial Grid Size")
    axes[1].grid(True, axis="y", ls="--", alpha=0.45)
    axes[1].legend(fontsize=6.6, loc="upper right", ncol=2)

    sub3 = df[df["axis"] == "watchdog"].copy()
    x3 = np.arange(len(sub3))
    lbls3 = ["Off", "T=60", "T=15", "T=6", "Adapt.\n60/6"]
    axes[2].bar(x3 - 0.18, sub3["supp_mean"], 0.35, color="#15803d", label="Suppression (%)")
    axes[2].bar(x3 + 0.18, sub3["via_acc_w15"], 0.35, color="#c2410c", label="VIA W15 Acc. Cov.")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(lbls3, fontsize=7.0)
    axes[2].set_xlabel("Watchdog Schedule")
    axes[2].set_ylim(0, 114)
    axes[2].set_title("(c) Watchdog & Adaptive Switching")
    axes[2].grid(True, axis="y", ls="--", alpha=0.45)
    axes[2].legend(fontsize=6.6, loc="upper right", ncol=2)

    plt.tight_layout()
    save_both(fig, "fig_ablations_real")


def make_scheduler_live():
    cpath = os.path.join(RES_PROC, "live_gpu_scheduler_summary.csv")
    if not os.path.exists(cpath):
        return
    df = pd.read_csv(cpath)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.9), dpi=300)
    x = np.arange(len(df))
    short = [_short_label(c) for c in df["config"]]

    ax1.bar(x - 0.18, df["mean_n_acc"], 0.35, color="#0284c7", label="Accepted Passes ($N_{\\mathrm{acc}}$)")
    ax1.bar(x + 0.18, df["mean_n_drop"], 0.35, color="#dc2626", label="Busy-Skip Dropped ($N_{\\mathrm{drop}}$)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, rotation=28, ha="right", fontsize=6.9)
    ax1.set_ylabel("Mean Requests across 8 Test Clips")
    ax1.set_title("(a) Live RTX 2050 Busy-Skip Requests")
    ax1.grid(True, axis="y", ls="--", alpha=0.45)
    ax1.legend(fontsize=6.9)

    ax2.bar(x - 0.18, df["mean_active_j_per_clip"], 0.35, color="#7c3aed", label="Sampled Run-Energy Est. ($P_{\\mathrm{mean}}\\cdot t_{\\mathrm{wall}}$, J)")
    ax2.bar(x + 0.18, df["mean_stream_j_per_clip"], 0.35, color="#a78bfa", label="Modeled Stream Ext. (+8.53 W, J)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, rotation=28, ha="right", fontsize=6.9)
    ax2.set_ylabel("GPU Board Run-Energy Est. (J / Clip)")
    ax2.set_title("(b) Sampled GPU-Board Run Est. vs. Modeled Stream")
    ax2.grid(True, axis="y", ls="--", alpha=0.45)
    ax2.legend(fontsize=6.9)

    plt.tight_layout()
    save_both(fig, "fig_scheduler_live")


def make_camera_eps():
    jpath = os.path.join(RES_RAW, "camera_noise_and_latency.json")
    if not os.path.exists(jpath):
        return
    with open(jpath, "r", encoding="utf-8") as f:
        d = json.load(f)
    sw = pd.DataFrame(d["noise_calibration"]["eps_sweep"])
    fig, ax = plt.subplots(figsize=(6.4, 2.7), dpi=300)
    ax.plot(sw["eps_dn"], sw["mean_hamming_dist"], "o-", color="#0284c7", lw=1.8, label="Mean 2D dHash Hamming Dist.")
    ax.plot(sw["eps_dn"], sw["max_hamming_dist"], "s--", color="#c2410c", lw=1.4, label="Max 2D dHash Hamming Dist.")
    ax.set_xlabel(r"Dead-Zone $\varepsilon$ (DN)", fontsize=9.0)
    ax.set_ylabel("Norm. Hamming Dist. (vs. Frame 0)", fontsize=8.5)
    ax.set_title("Live Host Camera ($640{\\times}480$) Stationary Capture vs. Dead-Zone", fontsize=9.5)
    ax.grid(True, ls="--", alpha=0.45)
    ax.legend(fontsize=7.5)
    plt.tight_layout()
    save_both(fig, "fig_camera_eps")


def main():
    make_architecture()
    make_pareto_real()
    make_ablations_real()
    make_scheduler_live()
    make_camera_eps()
    print("Regenerated clean 300-DPI figures into", OUT_DIR)


if __name__ == "__main__":
    main()
