# SightLine Self-Recorded Egocentric Dataset Collection & Annotation Protocol

**Status:** Protocol ready for execution (zero self-recorded clips have been collected or labeled yet).  
**Institution:** National Institute of Electronics & Information Technology (NIELIT), Ropar Campus, Punjab, India  
**Maintainers:** Lovnish Verma, Prateek Dhar Dwivedi, Anita Budhiraja, Sarwan Singh

---

## 1. Objective & Scope

This protocol defines repeatable capture, privacy, and two-annotator ground-truth labeling procedures for self-recorded egocentric video clips spanning everyday assistive navigation scenarios. It supplements third-party public benchmarks (VIABench, PaSBench-Video) and must **only** be populated with genuinely recorded footage and real human annotations.

---

## 2. Target Environments & Clip Matrix

Record a minimum of **50 independent clips** (15–60 s each, total >= 25 minutes) across **five operational strata** (>= 10 clips per stratum), plus **>= 10 static/no-hazard negative control clips** for false-alert calibration:

| Stratum Code | Environment Description | Mandatory Dynamic / Risk Events | Lighting & Motion Conditions |
| :--- | :--- | :--- | :--- |
| `IND` | Indoor corridors, labs, doorways, offices | Unexpected swinging doors, chairs/carts in walkway, low tables, wet-floor signs | Fluorescent, mixed daylight-artificial, turn-around corners |
| `OUT` | Outdoor sidewalks & campus paths | Bollards, parked bicycles/two-wheelers, overhanging branches, uneven pavers, parked cars | Direct sunlight, cloud shadow, cast shadows, sensor micro-jitter |
| `XNG` | Street crossings & driveways | Approaching cars, motorcycles, e-rickshaws, scooters, pedestrian signal transitions | Traffic flow, camera pan before crossing |
| `STR` | Stairs, curbs, ramps, escalators | Ascending/descending flights, unmarked curbs, tactile paving transitions, handrail entry | Head pitch-down tilt (`-25 deg`), low contrast step edges |
| `CRD` | Crowds & congested marketplaces/lobbies | Close-passing pedestrians (`< 2.0 m`), sudden stops, shopping bags/carts | High multi-object motion, frequent occlusions |

Additional hardware noise calibration capture:
- **`FLAT_CAP`:** Record 300 consecutive frames (`10 s @ 30 fps`) with the camera stationary facing a matte neutral wall (plus a lens-covered dark capture) to empirically measure camera differential pixel noise $\sigma_{\mathrm{diff}}$ and validate the dHash dead-zone threshold $\varepsilon$.

---

## 3. Hardware Capture Specification

1. **Mounting:** Chest harness or eyeglass/temple clip mounted at sternal or eye height (pitch `-10 deg` to `-20 deg` so floor hazards within `1.5–4.0 m` remain inside the lower 60% of the FOV).
2. **Video Encoding:** Constant frame rate `30.0 fps` (or `60.0 fps` deterministically downsampled by stride 2), minimum `1280x720` (`720p`) or `1920x1080` (`1080p`), H.264/MP4, variable bitrate disabled where supported, auto-exposure logged, **audio muted/stripped during release if bystanders speak nearby**.
3. **File Naming Convention:** `<stratum>_<YYYYMMDD>_<sessionID>_<clipID>.mp4` (e.g., `XNG_20261210_s01_003.mp4`).
4. **Prohibited Practices:** Never stage artificial accidents that endanger the camera operator or bystanders; always walk with a sighted spotter when testing unfamiliar crossings or stairs.

---

## 4. Ethics, Consent & Privacy Governance

1. **Operator Consent:** Every camera wearer signs a written data-contribution release acknowledging egocentric video capture, storage path, and research publication terms.
2. **Bystander Privacy & Public-Space Minimisation:**
   - Do **not** intentionally film inside private residences, restrooms, medical facilities, or identifiable license plates/documents containing PII.
   - Do **not** retain identifiable voice recordings of unconsented bystanders (strip audio track unless evaluating speech-prompt triggers with consented speakers).
3. **De-Identification Before Repository Inclusion / Publication:**
   - Run automated face & license-plate blurring on any clip released publicly, saving raw original footage only in encrypted institutional storage (`NIELIT Ropar` local drive, never committed to Git).
   - Maintain a deletion log honoring opt-out requests within 72 hours.
4. **Human Participant (BLV) Compliance:** Recordings under this protocol collected by sighted researchers/volunteers with a spotter capture *environmental video* only; any study involving **blind and low-vision (BLV) human participants** additionally requires formal Institutional Review Board (IRB) approval before recruitment (`UNVERIFIED.md` & Section 7.2).

---

## 5. Two-Annotator Hazard Labeling Schema

Every clip must be labeled **independently** by **two trained annotators** (`annotator_A`, `annotator_B`) without seeing each other's labels before agreement scoring (`scripts/compute_kappa.py`).

### 5.1 Required CSV Schema (`data_collection/annotations_<annotator>.csv`)

| Column | Type | Allowed Values / Format | Definition |
| :--- | :--- | :--- | :--- |
| `clip_id` | string | e.g., `XNG_20261210_s01_003` | Exact filename stem matching manifest |
| `annotator_id` | string | `A`, `B`, or `adjudicator` | Unique annotator identifier |
| `fps` | float | e.g., `30.0` | Video frame rate |
| `num_frames` | int | `> 0` | Total decoded frame count in clip |
| `event_id` | string | `ev_01`, `ev_02`, ... (or `NONE` for negative controls) | Clip-unique sequential event ID |
| `onset_frame` | int | `[0, num_frames - 1]` | First frame where hazard/target is visibly clear enough to require warning |
| `end_frame` | int | `[onset_frame, num_frames - 1]` | Frame where hazard exits path, resolves, or contact becomes unavoidable |
| `hazard_class` | enum | See Section 5.2 | Normalized primary hazard category |
| `severity` | enum | `critical`, `moderate`, `informational` | Urgency tier |
| `notes` | string | Free text | Spatial position (`left`/`center`/`right`) and cue rationale |

### 5.2 Normalized Hazard Classes (`hazard_class`)

- `vehicle_approach` — Car, bus, truck, motorcycle, bicycle, or scooter entering/crossing path
- `pedestrian_close` — Pedestrian crossing path or closing within `<= 2.5 m`
- `drop_stairs_curb` — Ascending/descending stairs, unmarked curb, drop-off, pothole, or ramp
- `static_obstacle` — Pole, bollard, table, door, billboard, gate, or low overhang in path
- `camera_occlusion` — Hand, sleeve, hair, or object obscuring `>= 50%` of lens FOV
- `none` — Explicit zero-hazard negative-control clip (`onset_frame = -1`, `end_frame = -1`)

---

## 6. Inter-Annotator Agreement & Merging Workflow

1. Each annotator exports `annotations_A.csv` and `annotations_B.csv`.
2. Compute frame-level Cohen's $\kappa$, per-class agreement, and onset tolerance matching (`+/- 15 frames` = `+/- 0.5 s` at `30 fps`):
   ```bash
   python scripts/compute_kappa.py \
     --ann-a data_collection/annotations_A.csv \
     --ann-b data_collection/annotations_B.csv \
     --tolerance-frames 15 \
     --out-json results/raw/annotator_kappa.json
   ```
3. Merge and adjudicate disagreements (`|onset_A - onset_B| > 15` frames or class mismatch) via consensus pass (`scripts/merge_annotations.py`):
   ```bash
   python scripts/merge_annotations.py \
     --ann-a data_collection/annotations_A.csv \
     --ann-b data_collection/annotations_B.csv \
     --adjudication data_collection/adjudication.csv \
     --tolerance-frames 15 \
     --out-csv data_collection/merged_ground_truth.csv
   ```
4. Target reliability threshold before promoting self-recorded footage to primary evaluation: frame-level Cohen's $\kappa \ge 0.70$ and tolerance-matched event $F_1 \ge 0.80$.
