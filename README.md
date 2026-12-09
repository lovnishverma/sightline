<p align="center">
  <img src="assets/logo.svg" width="100" height="100" alt="SightLine Logo" />
</p>

<h1 align="center">SightLine</h1>
<h3 align="center">SightLine: Reference-Anchored Scene-Change Gating for Energy-Aware Assistive Vision-Language Models</h3>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.10-blue.svg" alt="Python 3.10" />
  <img src="https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-ee4c2c.svg" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Format-Springer%20LNCS-green.svg" alt="Springer LNCS" />
  <a href="https://doi.org/10.5281/zenodo.25022718"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25022718.svg" alt="DOI: 10.5281/zenodo.25022718" /></a>
  <a href="https://unleashllm.in/#story/e2-sightline"><img src="https://img.shields.io/badge/Project%20Story-UnleashLLM-7c3aed.svg" alt="UnleashLLM Project Story" /></a>
</p>

<p align="center">
  <strong>Featured Project Story:</strong> <a href="https://unleashllm.in/#story/e2-sightline">https://unleashllm.in/#story/e2-sightline</a>
</p>

---

## Scope & Research Thesis

**SightLine** is an empirical systems study comparing multi-factor reference-anchored CPU gating against simpler watchdog-backed 1-in-flight pacing ahead of local `microsoft/Florence-2-base` (FP16) inference on a single-worker `NVIDIA GeForce RTX 2050` Laptop GPU for blind and low-vision (BLV) assistive workflows (note: interactive CLI defaults in `src/config.py` and `configs/default_profiles.yaml` default to `microsoft/Florence-2-large-ft` unless overridden via `SIGHTLINE_MODEL_NAME`).

> **Important Scope Statement:** SightLine runs end-to-end on workstation hardware and is evaluated on public datasets (`VIABench` MIT, `PaSBench-Video` CC-BY-NC-4.0) with channel-disjoint VIABench splits. It is **not field-validated**, **not a certified medical or mobility aid**, **has not been measured on physical Jetson Orin Nano hardware**, and **has not undergone BLV human-subject testing** (see [`UNVERIFIED.md`](UNVERIFIED.md)). No benchmark video files are redistributed in this repository.

---

## Key Empirical Findings (Verified by `scripts/verify_ledger.py`)

Evaluated across **328 real videos (180.99 min / 3.017 h, 291,461 frames)**—**49 VIABench clips** (channel-disjoint `0/5` overlap: `20` tuning / `29` test) and **279 PaSBench Daily Life clips** (`138` tuning / `141` test)—with equal-budget (`N_grid = 8`) uniform tuning (`n = 158`) and held-out evaluation (`n = 170`):

1. **Frame-Count Watchdogs Drive Accepted-Pass Arrival Coverage:** Disabling the watchdog collapses SightLine++ accepted-pass $W=15$ arrival coverage (start timestamp only) on VIABench from **`99.9%` to `1.8%`** and PaSBench $[r,a]$ accepted-pass arrival coverage from **`100.0%` to `9.5%`**. Adding the same adaptive `60/6`-frame heartbeat lifts every tuned change detector to **`96.6%–99.9%` VIABench W15** and **`100.0%` PaSBench** accepted-pass arrival coverage; static **`T=15` frames** hits `93.2%` suppression, `0.5%` drops, `66.0%` modeled worker occupancy, `100.0%` arrival coverage, and `92.9 trig/min` no-risk gate triggers (varying in elapsed seconds across 10–30 fps clips).
2. **Simpler $\le 1$-in-Flight Baselines Outperform Multi-Factor SightLine on Public Data:** Paired with the `60/6`-frame heartbeat, reimplemented **`Glimpse-style (0.22) + WD`** reaches **`94.3%` suppression, `0.0%` drops, `57.2%` modeled occupancy, `98.7%` VIABench W15, `100.0%` PaSBench `[r,a]` accepted-pass arrival coverage, and `73.5 trig/min`**—beating `SightLine Endurance` (`91.2%` supp., `52.1%` occ., `30.3%` drops, `104.2 trig/min`) and `SightLine++` (`88.7%` supp., `62.9%` occ., `37.6%` drops, `149.6 trig/min`). Dead-zone $\varepsilon \in [0, 15]$, RGB histogram ($\beta=0.20$), cooldown ($T_{\mathrm{cool}}=6$ vs `0`: exact `0.0` diff), and $4\times 4$ ROI pooling show zero or net-negative efficiency gains on compressed video.
3. **Live RTX 2050 GPU-Board Power (`nvidia-smi` 1 s poll) & Caption Keyword Case Study (8 Held-Out Clips, 174.1 s):** Idle GPU board power is **`8.53 W`** (`618.9 MiB` peak VRAM). Sampled-power-derived GPU-board active-run energy estimates (excluding CPU, display, RAM, and camera draw) are **`398.6 J/clip`** for frame-triggered Continuous (`17.9 W`, `91.5%` drops); `Periodic k=12` `278.7 J` (`29.5%` drops); `Glimpse-style + WD` **`339.0 J` (`0.0%` drops, `8/8` accepted-pass arrival, `7/8` caption keyword match)**; `SightLine Endurance Closed-Loop` `306.1 J` (`81.0%` VLM-worker occupancy, `54.8%` drops, `8/8` arrival, `7/8` cap match). Even when every window sees an accepted-pass arrival (`8/8`), raw Florence-2 `<CAPTION>` matches ground-truth annotation keywords on **`7/8` (87.5%)** events.

---

## Reproducing All Results & Verifying the Ledger

```bash
pip install -r requirements.txt
bash run_all.sh
```
On Windows PowerShell (where `pdflatex` may be absent), compile the standalone submission source via [Tectonic](https://tectonic-typesetting.github.io/):
```powershell
tectonic submission_package\SightLine_Submission_Final.tex
```

Modular scripts & artifacts:
- `pytest tests/ -v` — Run all `35` unit, state-machine, audio-queue, baseline+WD parity, kappa/merge, and fast-cache equivalence tests.
- `scripts/download_real_datasets.py` — Deterministically curate VIABench (channel-disjoint `0/5` overlap -> `configs/splits.json`, `results/processed/split_audit.json`) + PaSBench-Video (`results/processed/dataset_manifest.csv`).
- `scripts/build_real_feature_cache.py` — Cache preview features locally under `data/cache/`.
- `scripts/run_real_experiments.py` — Run equal-budget (`N_grid = 8`) tuning on `n=158` and held-out evaluations/ablations on `n=170`.
- `scripts/run_live_gpu_scheduler.py` — Execute live 8-clip Florence-2 FP16 RTX 2050 case study with 1 s `nvidia-smi` power logging and caption keyword scoring.
- `scripts/measure_camera_noise_and_latency.py`, `scripts/bench_cpu_latency.py`, `scripts/bench_audio_preemption.py`, `scripts/run_synthetic_sanity.py` — Hardware latency/noise and synthetic Scenario A–E sanity suite.
- `scripts/build_paper_tables.py`, `scripts/generate_paper_figures.py`, `scripts/verify_ledger.py` — Regenerate `submission_package/generated/*.tex`, `submission_package/figures/*`, verify ledger consistency, and compile `submission_package/SightLine_Submission_Final.pdf` (copied to `paper/SightLine.pdf`).

---

## Repository Structure

- `src/` — Implemented `PrioritySceneGate`, baseline & `+WD` gates (`src/vision/baselines.py`), Florence-2 engine, `AudioQueue`, TTS, and Gradio UI.
- `scripts/` — Dataset curation, feature cache, equal-budget benchmark, live RTX 2050 power scheduler, figure/table builders, and `verify_ledger.py`.
- `data_collection/PROTOCOL.md` — IRB-ready self-recording & two-annotator labeling protocol (`compute_kappa.py`, `merge_annotations.py`).
- `results/` — Raw JSON/CSV logs (`results/raw/`) and summary tables (`results/processed/`).
- `paper/` — Contains exclusively the latest 12-page paper deliverables (`SightLine.pdf` and `SightLine.docx`).
- `submission_package/` — Self-contained 12-page LaTeX & reproducibility bundle (`SightLine_Submission_Final.tex`, `SightLine_Submission_Final.pdf`, `SightLine_Reproducibility_Notes.md`, `SightLine_Change_Log.md`, `SightLine_Claim_Evidence_Audit.csv`, plus `.bib`/`.cls`/`.bst`/`generated/`/`figures/`).
- `CLAIMS_LEDGER.md`, `CHANGELOG.md`, `UNVERIFIED.md`, `SUBMISSION_NOTE.md` — Audit logs, unverified boundary items, and program chair disclosure note.
