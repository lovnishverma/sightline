"""
Decode all clips listed in results/processed/dataset_manifest.csv ONCE and save compact
per-frame feature caches into data/cache/<clip_id>.npz using multiprocessing.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.real_feature_cache import extract_clip_features

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_PATH = os.path.join(BASE_DIR, "results", "processed", "dataset_manifest.csv")
CACHE_DIR = os.path.join(BASE_DIR, "data", "cache")


def _init_worker():
    import cv2
    cv2.setNumThreads(1)


def _process_one(args):
    clip_id, rel_path = args
    out_path = os.path.join(CACHE_DIR, f"{clip_id}.npz")
    if os.path.exists(out_path):
        return clip_id, "cached", 0
    vid_path = os.path.join(BASE_DIR, rel_path)
    feats = extract_clip_features(vid_path, max_fps=30.0)
    np.savez(out_path, **feats)
    return clip_id, "ok", int(len(feats["t_sec"]))


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    df = pd.read_csv(MANIFEST_PATH)
    # Process shortest clips first so early progress logging is continuous
    df = df.sort_values("num_frames")
    items = [(r["clip_id"], r["rel_path"]) for _, r in df.iterrows()]
    print(f"Building feature cache for {len(items)} clips into {CACHE_DIR}...", flush=True)
    t0 = time.time()

    workers = min(8, os.cpu_count() or 6)
    done = 0
    errs = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        futs = {ex.submit(_process_one, it): it[0] for it in items}
        for fut in as_completed(futs):
            done += 1
            cid = futs[fut]
            try:
                _, status, n_f = fut.result()
            except Exception as exc:
                errs += 1
                print(f"  ERR {cid}: {exc}", flush=True)
            if done % 30 == 0 or done == len(items):
                print(f"  Cached {done}/{len(items)} clips in {time.time()-t0:.1f}s (errors={errs})", flush=True)


if __name__ == "__main__":
    main()
