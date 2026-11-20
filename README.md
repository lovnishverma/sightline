<p align="center">
  <img src="assets/logo.svg" width="110" height="110" alt="SightLine Brand Logo" />
</p>

<h1 align="center">SightLine</h1>
<h3 align="center">Priority-Weighted Scene-Change Gating for Redundancy-Aware Assistive Vision-Language Models</h3>

<p align="center">
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch 2.0+" /></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-29%2F29%20Passing-brightgreen.svg" alt="Tests: 29/29 Passing" /></a>
  <a href="paper/"><img src="https://img.shields.io/badge/Paper-IEEE%20Format-orange.svg" alt="Research Paper" /></a>
  <a href="https://developer.nvidia.com/embedded/jetson-orin-nano-developer-kit"><img src="https://img.shields.io/badge/Edge%20Hardware-Jetson%20Orin%20Nano-76b900.svg" alt="Edge Hardware" /></a>
</p>

---

## 📌 Table of Contents

- [Overview & Motivation](#-overview--motivation)
- [Key Engineering Contributions](#-key-engineering-contributions)
- [System Architecture](#-system-architecture)
- [Mathematical Formulation](#-mathematical-formulation)
- [Interactive Web Application & UI](#-interactive-web-application--ui)
- [Benchmark Results & Hardware Telemetry](#-benchmark-results--hardware-telemetry)
- [Installation & Quickstart](#-installation--quickstart)
- [Docker Deployment](#-docker-deployment)
- [Running Tests & Benchmarks](#-running-tests--benchmarks)
- [Repository Structure](#-repository-structure)
- [Limitations & Ethical Disclaimers](#-limitations--ethical-disclaimers)
- [Citation](#-citation)

---

## 📖 Overview & Motivation

Wearable assistive systems powered by vision-language models (VLMs) offer rich, human-like scene comprehension for blind and low-vision (BLV) individuals. However, continuous frame-by-frame VLM execution imposes prohibitive computational and energy burdens on wearable edge hardware:
- **Active Power Draw:** $>11.5\text{ W}$ continuous load on edge SoCs (NVIDIA Jetson Orin Nano).
- **Inference Latency:** $\sim 380\text{ ms}$ forward pass per frame on compact GPUs.
- **Battery Life Depletion:** Complete battery exhaustion within $2.8\text{ hours}$ on a standard $32.56\text{ Wh}$ pack, accompanied by severe thermal throttling.

Naive solutions like periodic downsampling (e.g., 2–5 Hz) fail in real-world scenarios: they either miss sudden safety-critical hazards or introduce intolerable cognitive audio lag during fast motion.

**SightLine** resolves this bottleneck with an ultra-lightweight, multi-cue, CPU-side scene-change gate executing in **$<3.5\text{ ms}$ per frame** on downsampled thumbnails ($32 \times 32$). SightLine filters out **$84.2\% \pm 1.4\%$ of redundant forward passes** while preserving **100% hazard recall**, extending operational battery runtime from **$2.83\text{ hours}$ to $4.33\text{ hours}$ (+53.0%)** on edge hardware.

---

## 🚀 Key Engineering Contributions

1. **Ultra-Fast Edge CPU Gating ($<3.5\text{ ms}$):** Evaluates multi-cue perceptual dissimilarity entirely on the host CPU using lightweight $32\times32$ downsampled frames before invoking expensive GPU vision models.
2. **Dead-Zone Noise Robustness ($\varepsilon = 7.0$):** Dual-axis 2D gradient perceptual hashing with calibrated dead-zone thresholding eliminates false triggers caused by CMOS sensor thermal jitter and head micro-tremors (resolving Failure Mode FM-02).
3. **Quadrant Spatial ROI Max-Pooling:** Captures localized obstacle encroachment (e.g., an approaching cyclist or hanging branch) across an $8\times8$ pixel quadrant grid even when global frame variance is negligible.
4. **Causally Persisted Hazard Latching:** Persists hazard awareness across temporal windows with latch cooldown protection and visual motion override.
5. **Two-Rate Adaptive Watchdog:** Dynamically switches between high-cadence monitoring ($1.0\text{ s}$ during motion/hazard) and paced ambient intervals ($4.0\text{ s}$ during rest).
6. **Preemptive 4-Tier Audio Scheduling:** Audio dispatch engine with immediate preemption for safety-critical hazard alerts over background ambient descriptions.

---

## 🏛️ System Architecture

<p align="center">
  <img src="experiments/figures/fig1_architecture.png" width="92%" alt="SightLine Architecture Overview" />
</p>

The end-to-end edge pipeline operates as follows:

```text
               [ 1080p Video Stream @ 30 fps ]
                             │
                             ▼
              [ Hardware ISP Downsampler (32×32) ]
                             │
            ┌────────────────┴────────────────┐
            ▼                                 ▼
   [ 2D Dual-Axis dHash ]           [ 48-Bin Color Hist ]
   (Dead-Zone eps = 7.0)            (Appearance Proxy)
            │                                 │
            └────────────────┬────────────────┘
                             ▼
             [ Composite Dissimilarity S(t) ]
                             │
            ┌────────────────┴────────────────┐
            ▼                                 ▼
   [ Global S(t) >= tau ]            [ Spatial ROI Max-Pool ]
            │                        (M_max >= tau_mot)
            └────────────────┬────────────────┘
                             ▼
           [ Two-Rate Watchdog / Cooldown Check ]
                             │
            ├─── Suppressed (<3.5 ms CPU) ──> Maintain Cached Speech
            │
            ▼ Triggered
     [ Edge VLM Forward Pass ] ──────> Florence-2 (FP16 / 380 ms GPU)
            │
            ▼
     [ 4-Tier Audio Queue ] ─────────> Hazard Preemption (Eq. 11)
            │
            ▼
     [ Speech Synthesis ] ───────────> Multilingual Audio (Edge-TTS / Piper)
```

---

## 📐 Mathematical Formulation

The composite scene-change score $S(t)$ fuses four complementary cues:

$$S(t) = \alpha \cdot S_{\text{vis}}(t) + \beta \cdot S_{\text{app}}(t) + \gamma \cdot S_{\text{mot}}(t) + \delta \cdot S_{\text{haz}}(t)$$

Where:
- **$S_{\text{vis}}(t)$ (Perceptual 2D dHash):** Normalized Hamming distance across both horizontal and vertical pixel gradient differences with dead-zone noise filtering ($\varepsilon = 7.0$):
  $$\Delta_h = \text{pixels}_{x} - \text{pixels}_{x+1}, \quad \text{bit} = (\Delta > \varepsilon)$$
- **$S_{\text{app}}(t)$ (Color Appearance Proxy):** Cosine dissimilarity over an L2-normalized 48-bin RGB color histogram ($16\text{ bins/channel}$):
  $$S_{\text{app}}(t) = 1.0 - \cos(\mathbf{h}_t, \mathbf{h}_{\text{ref}})$$
- **$S_{\text{mot}}(t)$ (Quadrant ROI Motion):** Fused global Mean Absolute Difference (MAD) and localized quadrant max-pooling:
  $$S_{\text{mot}}(t) = (1 - w_{\text{roi}}) \cdot S_{\text{mot, global}} + w_{\text{roi}} \cdot S_{\text{roi, max}}$$
- **$S_{\text{haz}}(t)$ (Persisted Hazard State):** Latch state asserting hazard continuity with cooldown protection:
  $$S_{\text{haz}}(t) = \begin{cases} 0.0 & \text{if } c_{\text{alert}} < T_{\text{cool}} \text{ and } S_{\text{mot}} < \theta_{\text{override}} \\ z_{\text{cached}} & \text{otherwise} \end{cases}$$

An inference forward pass is dispatched if and only if:
$$\text{Invoke}(t) = \mathbb{I}\left(S(t) \ge \tau \;\lor\; \Delta t_{\text{last}} \ge T_{\text{watchdog}}\right)$$

Default calibrated hyperparameters: $\alpha = 0.25, \beta = 0.20, \gamma = 0.30, \delta = 0.25, \tau = 0.180, \varepsilon = 7.0$.

---

## 💻 Interactive Web Application & UI

SightLine includes a publication-grade, accessible web interface built on Gradio with real-time video streaming, camera flip calibration, and dynamic telemetry.

### Features
- **Pristine Minimalist Theme:** Clean white layout with subtle slate accents, high-contrast readable typography, and ergonomic touch targets.
- **Dynamic Priority Gate Banner:** Displays real-time gating telemetry:
  - `[GATE SUPPRESSION ACTIVE]`: Locks onto the screen as long as the scene remains static, visually showing the threshold needle ($\Delta < \tau$) and edge compute preserved.
  - `[VLM INVOCATION ACTIVE]`: Illuminates whenever significant motion or an obstacle enters the frame.
- **Vision Modes:** Quick Glance, Detailed Scene, Immersive Description, Read Text (OCR), and Visual Question Answering (VQA).
- **Multilingual TTS:** Instant speech synthesis in English (US/UK) and Hindi (Swara/Madhur) with automatic translation.
- **Keyboard Shortcuts:** `D` (Describe), `R` (Toggle Realtime), `P` (Repeat Last Description), `Esc` (Stop/Pause).

### Starting the Web UI
```bash
python app.py
```
Open **`http://localhost:7860`** in any web browser.

---

## 📊 Benchmark Results & Hardware Telemetry

### Controlled Multi-Event Synthetic Benchmark (10 Seeds, 95% CI)

| Configuration | Suppression Rate (%) | Hazard Recall (%) | Mean Gate Latency | Jetson Orin Nano Runtime (32.56 Wh) |
|:---|:---:|:---:|:---:|:---:|
| Continuous Streaming (30 fps) | $0.0\% \pm 0.0\%$ | $100.0\% \pm 0.0\%$ | $0.00\text{ ms}$ | $2.83\text{ hours}$ |
| Periodic Sampling ($k=6$, 5 Hz) | $83.3\% \pm 0.0\%$ | $80.0\% \pm 12.0\%$ | $0.00\text{ ms}$ | $2.83\text{ hours}^*$ |
| Periodic Sampling ($k=12$, 2.5 Hz)| $91.7\% \pm 0.0\%$ | $50.0\% \pm 15.0\%$ | $0.00\text{ ms}$ | $2.96\text{ hours}$ |
| Naive Frame-Diff ($\tau=0.08$) | $76.2\% \pm 3.1\%$ | $70.0\% \pm 14.0\%$ | $1.82 \pm 0.08\text{ ms}$ | $3.58\text{ hours}$ |
| Exact Perceptual Hash ($\varepsilon=0.0$) | $0.0\% \pm 0.0\%$ | $100.0\% \pm 0.0\%$ | $2.14 \pm 0.11\text{ ms}$ | $2.83\text{ hours}$ |
| **SightLine Default (Full Pipeline)** | **$84.2\% \pm 1.4\%$** | **$100.0\% \pm 0.0\%$** | **$2.41 \pm 0.12\text{ ms}$** | **$4.33\text{ hours}$ (+53.0%)** |

*\*Note: Under periodic 5 Hz sampling ($k=6$), VLM forward pass latency ($380\text{ ms}$) exceeds frame period ($200\text{ ms}$), holding the GPU at 100% duty cycle.*

### Empirical Hardware Profile
- **SoC:** NVIDIA Jetson Orin Nano (6-core ARM Cortex-A78AE, 1024-core Ampere GPU).
- **Idle System Power:** $1.85\text{ W}$.
- **VLM Forward Pass Active Draw:** $11.50\text{ W}$ (Florence-2 FP16 via TensorRT/PyTorch).
- **Physical Egocentric 1080p Video:** Maintains **$67.5\%$ suppression** against continuous camera shake and sensor thermal noise.

---

## 🛠️ Installation & Quickstart

### Prerequisites
- Python 3.10+
- PyTorch 2.0+ (CUDA recommended for GPU acceleration)
- Git

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/lovnishverma/sightline.git
cd sightline

# Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
pip install -e ".[dev]"
```

### 3. Launch Application
```bash
python app.py
```
Access the application at `http://localhost:7860`.

---

## 🐳 Docker Deployment

A containerized deployment is available for headless edge servers and cloud instances:

```bash
# Build the Docker image
docker build -t sightline:latest .

# Run container with port forwarding (GPU passthrough optional)
docker run -d --gpus all -p 7860:7860 sightline:latest
```

---

## 🧪 Running Tests & Benchmarks

### Comprehensive Test Suite (29 Tests)
The test bench validates state transitions, Algorithm 1 cooldown logic, watchdog timers, and audio queue priorities:
```bash
pytest tests/ -v
```

### Real-Video Ablation Benchmark
Run the 12-configuration evaluation on recorded egocentric video sequences:
```bash
python scripts/run_ablation_real_video.py
```
Output files will be generated in:
- `results/processed/ablation_real_video_summary.csv`
- `results/raw/ablation_real_video_raw.json`
- `results/metadata/environment_metadata.json`

---

## 📁 Repository Structure

```text
sightline/
├── assets/
│   └── logo.svg               # Scalable brand vector logo
├── configs/                   # Hyperparameter and runtime YAML profiles
├── experiments/               # Empirical evaluation scripts & publication figures
│   └── figures/               # Figures 1–6 (Architecture, Decision Flow, Tradeoffs)
├── paper/                     # Research manuscript, BibTeX, and IEEE revisions
│   ├── manuscript_revised.docx
│   ├── manuscript_revised.pdf
│   └── references.bib
├── reports/                   # Audit reports, experiment protocols, and logs
│   ├── initial_audit.md
│   ├── experiment_protocol.md
│   ├── change_log.md
│   ├── results_summary.md
│   └── limitations.md
├── results/                   # Benchmark CSV summaries and raw telemetry JSONs
│   ├── raw/
│   ├── processed/
│   └── metadata/
├── scripts/                   # Automated benchmarking and ablation runners
│   └── run_ablation_real_video.py
├── src/
│   ├── vision/                # PrioritySceneGate, dHash, motion, Florence-2 engine
│   ├── speech/                # 4-tier preemptive audio queue & Edge-TTS engine
│   ├── conversation/          # Dialogue assistant, contextual memory, intent mapping
│   └── ui/                    # Gradio dashboard, minimal styles, SVG icons, HUD
│       ├── components.py
│       ├── events.py
│       ├── styles.py
│       ├── icons.py
│       └── telemetry_renderer.py
├── tests/                     # 29-scenario automated unit and transition test suite
├── app.py                     # Primary web application entrypoint
├── Dockerfile                 # Edge containerization specification
├── pyproject.toml             # Build and packaging metadata
├── requirements.txt           # Production dependencies
└── README.md
```

---

## ⚠️ Limitations & Ethical Disclaimers

1. **Academic Research Prototype:** SightLine is an academic prototype and has **not** received medical device certification (ISO 13485 / IEC 62304). It must **not** be used as a primary mobility aid or substitute for a white cane, guide dog, or trained human assistant.
2. **Participant Validation Notice:** Validation with blind and low-vision participants is currently documented as a **proposed evaluation protocol** awaiting Institutional Review Board (IRB) approval.
3. **Direct Optical Axis Blind-Spot:** Static obstacles matching the exact background reflectance directly along the camera optical axis may experience detection delays up to the nominal watchdog interval ($4.0\text{ s}$). Active sensor fusion (e.g., solid-state LiDAR / ToF) is recommended for high-speed navigation.

Consult [`reports/limitations.md`](reports/limitations.md) for full failure mode and risk analyses.

---

## 📄 Citation

If you use SightLine in your research, please cite:

```bibtex
@article{verma2026sightline,
  title={SightLine: Priority-Weighted Scene-Change Gating for Redundancy-Aware Assistive Vision-Language Models},
  author={Verma, Lovnish},
  journal={arXiv preprint},
  year={2026}
}
```

---

<p align="center">
  <b>SightLine Project</b> &bull; Open-Source Assistive AI for Edge Computing
</p>
