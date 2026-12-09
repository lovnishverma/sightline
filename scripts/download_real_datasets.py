"""
Deterministic curation, download, probing, and 50/50 Tuning/Held-Out Test splitting
of real-world streaming video datasets for SightLine:
  1. MCG-NJU/VIABench (MIT License): authentic first-person footage recorded by BLV users,
     with timestamped Proactive Reminder annotations.
  2. beingbetter11643/PaSBench-Video (CC-BY-NC-4.0): complete non-CCTV Daily Life subset
     (smarthome, smarthome_fp, oops) with risk_start_frame / accident_frame and no_risk controls.
"""

import argparse
import os
import json
import csv
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

SEED = 42
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CONFIGS_DIR = os.path.join(BASE_DIR, "configs")

# Channel-disjoint VIABench split (0/5 overlapping source channels between tuning and test)
VIA_TUNING_CHANNELS = {"3_douyin_2_c", "4_bilibili_c"}
VIA_TEST_CHANNELS = {"5_douyin_1_c", "6_youtube_c", "7_youtube_shorts_c"}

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


def probe_video(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    dur = (n_frames / fps) if (fps > 0 and n_frames > 0) else 0.0
    return {
        "fps": round(fps, 4),
        "num_frames": n_frames,
        "width": w,
        "height": h,
        "duration_sec": round(dur, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Curate and split VIABench + PaSBench-Video datasets.")
    parser.add_argument("--local-only", action="store_true", help="Use already-downloaded files in data/ without contacting Hugging Face Hub.")
    args = parser.parse_args()

    os.makedirs(os.path.join(DATA_DIR, "viabench"), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "pasbench"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "processed"), exist_ok=True)
    os.makedirs(CONFIGS_DIR, exist_ok=True)

    rng = random.Random(SEED)

    if not args.local_only:
        api = HfApi()
        # 1. Ensure annotation files exist locally
        for fname in ["README.md", "annotations/proactive_reminder.json"]:
            hf_hub_download("MCG-NJU/VIABench", fname, repo_type="dataset", local_dir=os.path.join(DATA_DIR, "viabench"))
        for fname in ["README.md", "annotations/README.md", "annotations/test_annotations.csv", "test/metadata.csv"]:
            hf_hub_download("beingbetter11643/PaSBench-Video", fname, repo_type="dataset", local_dir=os.path.join(DATA_DIR, "pasbench"))

        # 2. Deterministically select stratified VIABench navigation subset (seed=42, <=25 MB, >=2 anns)
        via_sizes = {
            f.path: getattr(f, "size", 0)
            for f in api.list_repo_tree("MCG-NJU/VIABench", repo_type="dataset", recursive=True)
            if getattr(f, "path", "").endswith(".mp4")
        }
    else:
        via_sizes = None

    with open(os.path.join(DATA_DIR, "viabench/annotations/proactive_reminder.json"), "r", encoding="utf-8") as f:
        via_anns = json.load(f)

    by_source = {}
    for rel_path, meta in sorted(via_anns.items()):
        local_candidate = os.path.join(DATA_DIR, "viabench", rel_path)
        if via_sizes is not None:
            sz_mb = via_sizes.get(rel_path, 10**12) / (1024**2)
        elif os.path.exists(local_candidate):
            sz_mb = os.path.getsize(local_candidate) / (1024**2)
        else:
            continue
        anns = meta.get("annotations", [])
        tasks = {a.get("task") for a in anns}
        if sz_mb <= 25.0 and len(anns) >= 2 and (tasks & NAV_TASKS):
            src = rel_path.split("/")[2]
            by_source.setdefault(src, []).append(rel_path)

    selected_via = []
    # Stratified cap: up to 10 clips uniformly sampled per source (seed=42)
    for src in sorted(by_source.keys()):
        pool = sorted(by_source[src])
        k = min(10, len(pool))
        chosen = sorted(rng.sample(pool, k))
        for p in chosen:
            selected_via.append((src, p))

    print(f"Selected {len(selected_via)} VIABench navigation clips across {len(by_source)} sources.")

    # 3. Select complete non-CCTV Daily Life subset of PaSBench-Video
    pas_df = pd.read_csv(os.path.join(DATA_DIR, "pasbench/annotations/test_annotations.csv"))
    pas_sub = pas_df[pas_df["dataset"].isin(["smarthome", "smarthome_fp", "oops"])].copy()
    print(f"Selected {len(pas_sub)} PaSBench Daily Life clips (smarthome, smarthome_fp, oops).")

    # 4. Ensure videos are present locally
    downloaded = {}
    errors = []
    if args.local_only:
        for src, rel_path in selected_via:
            lp = os.path.join(DATA_DIR, "viabench", rel_path)
            if os.path.exists(lp):
                downloaded[("viabench", rel_path)] = lp
        for _, row in pas_sub.iterrows():
            repo_path = "test/" + row["file_name"]
            lp = os.path.join(DATA_DIR, "pasbench", repo_path)
            if os.path.exists(lp):
                downloaded[("pasbench", repo_path)] = lp
    else:
        tasks = []
        for src, rel_path in selected_via:
            tasks.append(("viabench", "MCG-NJU/VIABench", rel_path, os.path.join(DATA_DIR, "viabench")))
        for _, row in pas_sub.iterrows():
            repo_path = "test/" + row["file_name"]
            tasks.append(("pasbench", "beingbetter11643/PaSBench-Video", repo_path, os.path.join(DATA_DIR, "pasbench")))

        def _fetch(item):
            ds_name, repo_id, repo_path, ldir = item
            local_p = hf_hub_download(repo_id, repo_path, repo_type="dataset", local_dir=ldir)
            return (ds_name, repo_path, local_p)

        print(f"Downloading {len(tasks)} video files (cached files skipped automatically)...")
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(_fetch, t): t for t in tasks}
            done_cnt = 0
            for fut in as_completed(futs):
                done_cnt += 1
                try:
                    ds_name, repo_path, local_p = fut.result()
                    downloaded[(ds_name, repo_path)] = local_p
                except Exception as exc:
                    errors.append((futs[fut], str(exc)))
                if done_cnt % 40 == 0 or done_cnt == len(tasks):
                    print(f"  Progress: {done_cnt}/{len(tasks)} (errors={len(errors)})", flush=True)

    if errors:
        print("Download errors:", errors[:5])

    # 5. Probe every downloaded video & build dataset manifest + channel-disjoint VIABench split
    manifest_rows = []
    splits = {"seed": SEED, "tuning": [], "test": []}

    via_by_src = {}
    for src, rel_path in selected_via:
        local_p = downloaded.get(("viabench", rel_path))
        if not local_p or not os.path.exists(local_p):
            continue
        info = probe_video(local_p)
        if not info or info["num_frames"] <= 0 or info["fps"] <= 0:
            continue
        clip_id = "via__" + rel_path.replace("videos/reminder_vqa/", "").replace("/", "__").replace(".mp4", "")
        via_by_src.setdefault(src, []).append((clip_id, rel_path, local_p, info))

    for src in sorted(via_by_src.keys()):
        if src in VIA_TUNING_CHANNELS:
            split = "tuning"
        elif src in VIA_TEST_CHANNELS:
            split = "test"
        else:
            raise ValueError(f"Unmapped VIABench source channel: {src}")
        lst = sorted(via_by_src[src], key=lambda x: x[0])
        for clip_id, rel_path, local_p, info in lst:
            anns = via_anns[rel_path].get("annotations", [])
            nav_anns = [a for a in anns if a.get("task") in NAV_TASKS]
            manifest_rows.append({
                "clip_id": clip_id,
                "benchmark": "VIABench",
                "license": "MIT",
                "stratum": src,
                "risk_status": "proactive_events",
                "split": split,
                "rel_path": os.path.relpath(local_p, BASE_DIR).replace("\\", "/"),
                "fps": info["fps"],
                "num_frames": info["num_frames"],
                "width": info["width"],
                "height": info["height"],
                "duration_sec": info["duration_sec"],
                "n_events": len(anns),
                "n_nav_events": len(nav_anns),
                "file_bytes": os.path.getsize(local_p),
            })
            splits[split].append(clip_id)

    pas_by_ds = {}
    for _, row in pas_sub.iterrows():
        repo_path = "test/" + row["file_name"]
        local_p = downloaded.get(("pasbench", repo_path))
        if not local_p or not os.path.exists(local_p):
            continue
        info = probe_video(local_p)
        if not info or info["num_frames"] <= 0 or info["fps"] <= 0:
            continue
        clip_id = "pas__" + row["sample_id"]
        pas_by_ds.setdefault(row["dataset"], []).append((clip_id, row.to_dict(), local_p, info))

    for ds in sorted(pas_by_ds.keys()):
        lst = sorted(pas_by_ds[ds], key=lambda x: x[0])
        rng.shuffle(lst)
        mid = len(lst) // 2
        for idx, (clip_id, rdict, local_p, info) in enumerate(lst):
            split = "tuning" if idx < mid else "test"
            n_ev = 1 if rdict["risk_status"] == "risk" else 0
            manifest_rows.append({
                "clip_id": clip_id,
                "benchmark": "PaSBench-Video",
                "license": "CC-BY-NC-4.0",
                "stratum": ds,
                "risk_status": rdict["risk_status"],
                "split": split,
                "rel_path": os.path.relpath(local_p, BASE_DIR).replace("\\", "/"),
                "fps": info["fps"],
                "num_frames": info["num_frames"],
                "width": info["width"],
                "height": info["height"],
                "duration_sec": info["duration_sec"],
                "n_events": n_ev,
                "n_nav_events": n_ev,
                "file_bytes": os.path.getsize(local_p),
            })
            splits[split].append(clip_id)

    manifest_path = os.path.join(RESULTS_DIR, "processed", "dataset_manifest.csv")
    df_m = pd.DataFrame(manifest_rows)
    if manifest_rows:
        df_m.to_csv(manifest_path, index=False)
        print(f"\nSaved manifest ({len(manifest_rows)} clips) -> {manifest_path}")

    splits_path = os.path.join(CONFIGS_DIR, "splits.json")
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(f"Saved splits (tuning={len(splits['tuning'])}, test={len(splits['test'])}) -> {splits_path}")

    # Split channel/stratum audit
    via_tune_ch = sorted(set(df_m[(df_m["benchmark"] == "VIABench") & (df_m["split"] == "tuning")]["stratum"]))
    via_test_ch = sorted(set(df_m[(df_m["benchmark"] == "VIABench") & (df_m["split"] == "test")]["stratum"]))
    via_overlap = sorted(set(via_tune_ch) & set(via_test_ch))
    audit = {
        "viabench_tuning_channels": via_tune_ch,
        "viabench_test_channels": via_test_ch,
        "viabench_overlapping_channels": via_overlap,
        "viabench_overlap_count": len(via_overlap),
        "pasbench_note": "PaSBench-Video Daily Life metadata exposes no uploader or subject IDs; smarthome and smarthome_fp originate from the same overarching Toyota Smarthome source domain and are stratified 50/50 at the clip level.",
    }
    audit_path = os.path.join(RESULTS_DIR, "processed", "split_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"Split audit -> {audit_path}: VIABench overlapping channels = {len(via_overlap)}/5")

    print("\n=== DATASET SUMMARY ===")
    print(
        df_m.groupby(["benchmark", "split"]).agg(
            clips=("clip_id", "count"),
            hours=("duration_sec", lambda s: round(s.sum() / 3600.0, 3)),
            minutes=("duration_sec", lambda s: round(s.sum() / 60.0, 2)),
            events=("n_events", "sum"),
            nav_events=("n_nav_events", "sum"),
        )
    )


if __name__ == "__main__":
    main()
