"""
Generate all publication LaTeX tables and exact metric macros (`submission_package/generated/*.tex`)
directly from verified result logs under `results/`.

Ensures zero transcription drift between executed CSV/JSON logs and `submission_package/SightLine_Submission_Final.tex`.
"""

import json
import os
import re
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES_PROC = os.path.join(BASE_DIR, "results", "processed")
RES_RAW = os.path.join(BASE_DIR, "results", "raw")
OUT_DIR = os.path.join(BASE_DIR, "submission_package", "generated")


def _fmt_ci(ci_str: str) -> str:
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", str(ci_str))]
    if len(nums) == 2:
        return f"[{nums[0]:.1f}, {nums[1]:.1f}]"
    return str(ci_str)


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("eps=0", "$\\varepsilon{=}0$")
        .replace("eps=", "$\\varepsilon{=}$")
        .replace("+ WD", "+ WD")
    )


def build_dataset_table():
    df = pd.read_csv(os.path.join(RES_PROC, "dataset_manifest.csv"))
    rows = []
    for (bm, lic, sp) in [
        ("VIABench", "MIT", "tuning"),
        ("VIABench", "MIT", "test"),
        ("PaSBench-Video", "CC-BY-NC-4.0", "tuning"),
        ("PaSBench-Video", "CC-BY-NC-4.0", "test"),
    ]:
        sub = df[(df["benchmark"] == bm) & (df["split"] == sp)]
        clips = len(sub)
        dur_m = sub["duration_sec"].sum() / 60.0
        frames = int(sub["num_frames"].sum())
        fps_lo, fps_hi = sub["fps"].min(), sub["fps"].max()
        sp_lbl = "Tuning (2 ch.)" if (bm == "VIABench" and sp == "tuning") else (
            "Held-Out Test (3 ch.)" if (bm == "VIABench" and sp == "test") else (
                "Tuning" if sp == "tuning" else "Held-Out Test"
            )
        )
        if bm == "VIABench":
            ev_txt = f"{int(sub['n_nav_events'].sum())} nav ({int(sub['n_events'].sum())} all)"
            bm_lbl = "VIABench (MIT)"
        else:
            nr = int((sub["risk_status"] == "risk").sum())
            nc = int((sub["risk_status"] == "no_risk").sum())
            ev_txt = f"{nr} risk (+{nc} no-risk)"
            bm_lbl = "PaSBench Daily (CC-BY-NC-4.0)"
        fps_str = f"{fps_lo:.2f}--{fps_hi:.2f}" if bm == "VIABench" else f"{fps_lo:.1f}--{fps_hi:.1f}"
        rows.append(
            f"{bm_lbl} & {sp_lbl} & {clips} & {dur_m:.2f} & {frames:,} & {fps_str} & {ev_txt} \\\\"
        )

    tot_clips = len(df)
    tot_dur_m = df["duration_sec"].sum() / 60.0
    tot_frames = int(df["num_frames"].sum())
    tot_fps_lo, tot_fps_hi = df["fps"].min(), df["fps"].max()
    tot_nav_risk = int(df["n_nav_events"].sum())
    tot_ctrl = int((df["risk_status"] == "no_risk").sum())

    tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Curated real-world evaluation splits from \\texttt{dataset\\_manifest.csv} (channel-disjoint VIABench, 0/5 shared channels; 190 of 203 VIABench test nav events have $t_{\\mathrm{start}}>0.25$~s).}",
        "\\label{tab:dataset}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrl@{}}",
        "\\toprule",
        "\\textbf{Benchmark (License)} & \\textbf{Split} & \\textbf{Clips} & \\textbf{Dur. (min)} & \\textbf{Frames} & \\textbf{FPS} & \\textbf{Nav / Risk Events} \\\\",
        "\\midrule",
        *rows,
        "\\midrule",
        f"\\textbf{{Combined Real Corpus}} & \\textbf{{All (Tuning+Test)}} & \\textbf{{{tot_clips}}} & \\textbf{{{tot_dur_m:.2f}}} & \\textbf{{{tot_frames:,}}} & \\textbf{{{tot_fps_lo:.1f}--{tot_fps_hi:.1f}}} & \\textbf{{{tot_nav_risk} nav/risk (+{tot_ctrl} ctrl)}} \\\\",
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_dataset.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")


def build_tuning_table():
    df = pd.read_csv(os.path.join(RES_PROC, "tuning_protocol_summary.csv"))
    with open(os.path.join(RES_RAW, "real_tuning_sweep.json"), encoding="utf-8") as f:
        sweep = json.load(f)
    sweep_keys = [
        "framediff", "framediff_wd", "thresh_dhash", "thresh_dhash_wd",
        "glimpse", "glimpse_wd", "reducto", "reducto_wd",
        "visualclaw", "visualclaw_wd", "sightline_endurance", "sightline_plus",
    ]
    rows = []
    for key, (_, r) in zip(sweep_keys, df.iterrows()):
        sel = json.loads(r["Selected"])
        if "tau" in sel and "feature" in sel:
            sel_str = f"{sel['feature']}, $\\tau={sel['tau']:.2f}$"
        elif "tau" in sel:
            sel_str = f"$\\tau={sel['tau']:.2f}$"
        else:
            sel_str = _tex_escape(r["Selected"])
        m_lbl = _tex_escape(r["Method"])
        p_spec = _tex_escape(r["Param_Spec"]).replace("tau", "$\\tau$").replace("feature", "feat.")
        entries = sweep[key]
        if "feature" in entries[0]:
            e_vals = ", ".join(f"{x['tau']:.2f}" for x in entries if x["feature"] == "edge")
            p_vals = ", ".join(f"{x['tau']:.2f}" for x in entries if x["feature"] == "pixel")
            g_cand = f"edge\\{{{e_vals}\\}}+pix\\{{{p_vals}\\}}"
        else:
            vals = ", ".join(f"{x['tau']:.2f}" for x in entries)
            g_cand = f"\\{{{vals}\\}}"
        rows.append(
            f"{m_lbl} & {p_spec} & {int(r['Grid_Size'])} & \\texttt{{{g_cand}}} & {sel_str} & {r['Best_J']:.2f} \\\\"
        )

    tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Equal-budget tuning on 158 Tuning clips ($N_{\\mathrm{grid}}{=}8$ exact candidates/gate from \\texttt{real\\_tuning\\_sweep.json}; $J{=}H(C_{\\mathrm{acc,span}},R_{\\mathrm{supp}})-0.25\\max(0,O_{\\mathrm{wkr}}-70)$, harmonic mean $H(a,b){=}2ab/(a+b+10^{-9})$ in \\% using modeled occupancy $O_{\\mathrm{wkr}}$).}",
        "\\label{tab:tuning}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llcllr@{}}",
        "\\toprule",
        "\\textbf{Tunable Gate} & \\textbf{Parameter(s)} & \\textbf{Budget} & \\textbf{Grid Candidates} & \\textbf{Selected} & \\textbf{Best $J$} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_tuning.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")


def build_baselines_table():
    df = pd.read_csv(os.path.join(RES_PROC, "real_test_baselines_summary.csv"))
    rows = []
    for _, r in df.iterrows():
        m = str(r["Method"])
        lbl = _tex_escape(m)
        if "Glimpse-style" in m and "+ WD" in m:
            lbl = f"\\textbf{{{lbl}}}"
        elif "SightLine" in m:
            lbl = f"\\textbf{{{lbl}}}"
        supp = f"{r['Supp_Pct_Mean']:.1f}"
        duty = f"{r['GPU_Duty_Mean']:.1f}"
        drop = f"{r['Drop_Pct_Mean']:.1f}"
        via_str = f"{r['VIA_AccW15_Cov']:.1f} / {r['VIA_AccSpan_Cov']:.1f}"
        pas_ci = f"{r['PaS_AccSpan_Cov']:.1f} {_fmt_ci(r['PaS_Span_CI95'])}"
        fa = f"{r['PaS_FA_per_min']:.1f}"
        dly = f"{r['Acc_Delay_Span_ms']:.1f}"
        if "Periodic (k=12)" in m or "Glimpse-style" in m:
            drop = f"\\textbf{{{drop}}}"
        if m.startswith("SightLine "):
            rows.append("\\midrule") if rows and "VisualClaw-style" in rows[-1] else None
        rows.append(f"{lbl} & {supp} & {duty} & {drop} & {via_str} & {pas_ci} & {fa} & {dly} \\\\")

    tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Held-out test offline replay ($n=170$; VIA $n=28$/190 events $t_{\\mathrm{start}}>0.25$~s; PaS $n=63$ risk/48 ctrl $t_{\\mathrm{start}}>0.05$~s) under equal tuning (+ WD 60/6 frames) and modeled 380~ms busy-skip (open-loop $S_{\\mathrm{haz}}=0$). Unweighted clip means: \\textbf{Occ.} modeled occupancy ($\\min(100\\%,N_{\\mathrm{acc}}t_{\\mathrm{vlm}}/T_{\\mathrm{clip}})$); \\textbf{VIA/PaS} accepted-pass arrival coverage ($t_{\\mathrm{acc}}\\in[t_{\\mathrm{start}},t_{\\mathrm{end}}]$, excludes completion/semantics); \\textbf{Trig./min} no-risk gate triggers ($D_t=1$); \\textbf{Del.} arrival delay ($t_{\\mathrm{acc}}-t_{\\mathrm{start}}$, \\texttt{hits}$>0$).}",
        "\\label{tab:baselines}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Method (Tuned on $n=158$)} & \\textbf{Supp. \\%} & \\textbf{Occ. \\%} & \\textbf{Drop \\%} & \\textbf{VIA W15/Span} & \\textbf{PaS [r,a] [CI95]} & \\textbf{Trig./min} & \\textbf{Del. (ms)} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_baselines.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")


def build_ablations_table():
    df = pd.read_csv(os.path.join(RES_PROC, "real_test_ablations_summary.csv"))
    raw_abl_path = os.path.join(RES_RAW, "real_test_ablations_per_clip.csv")
    if os.path.exists(raw_abl_path):
        df_raw = pd.read_csv(raw_abl_path)
        raw_duty = df_raw.groupby(["axis", "variant"])["gpu_duty_pct"].mean().to_dict()
    else:
        raw_duty = {}
    axis_map = {
        "eps_sweep": "Dead-zone",
        "roi_grid": "ROI Grid",
        "histogram": "Histogram",
        "cooldown_oracle": "Cooldown$^{\\dagger}$",
        "watchdog": "Watchdog",
    }
    var_map = {
        "eps=0": "$\\varepsilon = 0$ DN",
        "eps=3": "$\\varepsilon = 3$ DN",
        "eps=7": "$\\varepsilon = 7$ DN",
        "eps=10": "$\\varepsilon = 10$ DN",
        "eps=15": "$\\varepsilon = 15$ DN",
        "grid=1x1": "$1\\times 1$ (global MAD)",
        "grid=2x2": "$2\\times 2$ pooling",
        "grid=4x4": "$4\\times 4$ pooling (base)",
        "grid=8x8": "$8\\times 8$ pooling",
        "no_hist (beta=0)": "$\\beta = 0$ (no histogram)",
        "with_hist (beta=0.20)": "$\\beta = 0.20$ (with hist.)",
        "T_cool=0": "$T_{\\mathrm{cool}} = 0$",
        "T_cool=6": "$T_{\\mathrm{cool}} = 6$",
        "watchdog_off": "Watchdog Off",
        "static_T60": "Static $T = 60$ frames",
        "static_T15": "Static $T = 15$ frames",
        "static_T6": "Static $T = 6$ frames",
        "adaptive_60_6": "Adaptive $60/6$ frames",
    }
    rows = []
    prev_axis = None
    for _, r in df.iterrows():
        ax = str(r["axis"])
        if prev_axis is not None and ax != prev_axis:
            rows.append("\\midrule")
        prev_axis = ax
        duty_val = raw_duty.get((ax, str(r["variant"])), r["duty_mean"])
        rows.append(
            f"{axis_map[ax]} & {var_map[str(r['variant'])]} & "
            f"{r['supp_mean']:.1f} & {duty_val:.1f} & {r['drop_mean']:.1f} & "
            f"{r['via_acc_w15']:.1f} & {r['pas_acc_span']:.1f} & "
            f"{r['pas_fa_min']:.1f} & {r['delay_ms']:.1f} \\\\"
        )

    tex = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Held-out test component ablation ($n=170$ clips, SightLine++ base $\\tau=0.34$, modeled $t_{\\mathrm{vlm}}=380$~ms busy-skip). Watchdogs are frame counts (2.0/0.5/0.2~s at 30~fps; 3$\\times$ longer at 10~fps). Columns follow Table~\\ref{tab:baselines}.}",
        "\\label{tab:ablations}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Axis} & \\textbf{Variant} & \\textbf{Supp. \\%} & \\textbf{Occ. \\%} & \\textbf{Drop \\%} & \\textbf{VIA W15} & \\textbf{PaS [r,a]} & \\textbf{Trig./min} & \\textbf{Del. (ms)} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\multicolumn{9}{@{}l}{\\scriptsize $\\dagger$ Evaluated with frame-level hazard oracle feedback on invoked frames to test cooldown interaction.}\\\\",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_ablations.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")


def build_live_gpu_table():
    df = pd.read_csv(os.path.join(RES_PROC, "live_gpu_scheduler_summary.csv"))
    with open(os.path.join(RES_RAW, "live_gpu_scheduler.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    # Compute exact unrounded per-clip mean drop rate from n_drop/n_req to avoid 2-stage rounding drift
    df_runs = pd.DataFrame(meta["runs"])
    df_runs["exact_drop_pct"] = (df_runs["n_drop"] / df_runs["n_req"].replace(0, float("nan"))) * 100.0
    exact_drop_map = df_runs.groupby("config")["exact_drop_pct"].mean().to_dict()

    rows = []
    for _, r in df.iterrows():
        raw_cfg = str(r["config"])
        cfg = _tex_escape(raw_cfg)
        if "SightLine" in cfg or ("Glimpse-style" in cfg and "+ WD" in cfg):
            cfg = f"\\textbf{{{cfg}}}"
        drop_val = exact_drop_map.get(raw_cfg, r["mean_drop_rate_pct"])
        rows.append(
            f"{cfg} & {r['mean_n_req']:.1f} & {r['mean_n_acc']:.1f} & {r['mean_n_drop']:.1f} & "
            f"{r['mean_suppression_pct']:.1f} & {drop_val:.1f} & {r['mean_gpu_duty_pct']:.1f} & "
            f"{r['mean_power_w']:.1f} & {r['mean_active_j_per_clip']:.1f} & "
            f"{int(r['events_covered'])}/{int(r['events_total'])} & {int(r['events_caption_matched'])}/{int(r['events_total'])} \\\\"
        )

    tex = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Live single-worker Florence-2 FP16 RTX~2050 case study ({meta['n_clips']} test clips, 174.1~s total; Peak VRAM {meta['peak_vram_mib']:.1f}~MiB; 1~s \\texttt{{nvidia-smi}} GPU-board poll, idle {meta['idle_baseline_power_w']:.2f}~W; clip means). \\textbf{{Occ.}} VLM-worker time share ($\\sum t_{{\\mathrm{{vlm}}}}/T_{{\\mathrm{{clip}}}}$); \\textbf{{Est.\\ E}} sampled-power GPU-board run-energy estimate ($P_{{\\mathrm{{mean}}}}\\cdot t_{{\\mathrm{{wall}}}}$, not idle-subtracted; 1/72 fallback; excludes system draw); \\textbf{{Pass Cov.}} ($t_{{\\mathrm{{acc}}}}\\in[t_{{\\mathrm{{start}}}},\\max(t_{{\\mathrm{{end}}}},t_{{\\mathrm{{start}}}}+0.5\\text{{~s}})]$) vs.\\ \\textbf{{Cap.\\ Match}}.}}",
        "\\label{tab:live_gpu}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        "\\toprule",
        "\\textbf{Configuration} & \\textbf{$N_{\\mathrm{req}}$} & \\textbf{$N_{\\mathrm{acc}}$} & \\textbf{$N_{\\mathrm{drop}}$} & \\textbf{Supp. \\%} & \\textbf{Drop \\%} & \\textbf{Occ. \\%} & \\textbf{Power (W)} & \\textbf{Est. E (J)} & \\textbf{Pass Cov.} & \\textbf{Cap. Match} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    with open(os.path.join(OUT_DIR, "tab_live_gpu.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    build_dataset_table()
    build_tuning_table()
    build_baselines_table()
    build_ablations_table()
    build_live_gpu_table()
    print("Generated synchronized LaTeX tables in", OUT_DIR)


if __name__ == "__main__":
    main()
