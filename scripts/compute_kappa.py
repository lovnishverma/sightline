"""
Compute inter-annotator agreement (frame-level Cohen's kappa, onset MAE, and
tolerance-matched event F1) between two independent SightLine hazard annotators.
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def cohen_kappa_binary(y_a: np.ndarray, y_b: np.ndarray) -> float:
    """Compute binary Cohen's kappa over boolean/0-1 frame arrays."""
    assert len(y_a) == len(y_b)
    n = len(y_a)
    if n == 0:
        return 0.0
    a = y_a.astype(int)
    b = y_b.astype(int)
    po = float(np.mean(a == b))
    pa1 = float(np.mean(a == 1))
    pb1 = float(np.mean(b == 1))
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def match_events_greedy(
    ev_a: List[Tuple[int, str]],
    ev_b: List[Tuple[int, str]],
    tolerance_frames: int,
    require_same_class: bool = True,
) -> Tuple[List[Tuple[int, int, int]], List[int], List[int]]:
    """
    Greedy minimum-distance bipartite matching between onset frames from annotator A and B.
    Returns:
        matches: list of (idx_a, idx_b, abs_frame_diff)
        unmatched_a: list of indices in ev_a
        unmatched_b: list of indices in ev_b
    """
    candidates = []
    for i, (fa, ca) in enumerate(ev_a):
        for j, (fb, cb) in enumerate(ev_b):
            if require_same_class and ca != cb:
                continue
            diff = abs(fa - fb)
            if diff <= tolerance_frames:
                candidates.append((diff, i, j))
    candidates.sort()

    used_a, used_b = set(), set()
    matches = []
    for diff, i, j in candidates:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            matches.append((i, j, diff))

    unmatched_a = [i for i in range(len(ev_a)) if i not in used_a]
    unmatched_b = [j for j in range(len(ev_b)) if j not in used_b]
    return matches, unmatched_a, unmatched_b


def evaluate_agreement(df_a: pd.DataFrame, df_b: pd.DataFrame, tolerance_frames: int = 15) -> Dict:
    """Compute clip-wise and pooled frame kappa + event matching metrics."""
    clips = sorted(set(df_a["clip_id"]).union(set(df_b["clip_id"])))
    pooled_a = []
    pooled_b = []

    total_tp = 0
    total_a = 0
    total_b = 0
    onset_diffs = []
    per_clip = {}

    for cid in clips:
        sub_a = df_a[(df_a["clip_id"] == cid) & (df_a["hazard_class"] != "none") & (df_a["onset_frame"] >= 0)]
        sub_b = df_b[(df_b["clip_id"] == cid) & (df_b["hazard_class"] != "none") & (df_b["onset_frame"] >= 0)]

        nf_candidates = list(df_a[df_a["clip_id"] == cid]["num_frames"]) + list(df_b[df_b["clip_id"] == cid]["num_frames"])
        n_frames = int(max(nf_candidates)) if nf_candidates else 0

        mask_a = np.zeros(n_frames, dtype=int)
        mask_b = np.zeros(n_frames, dtype=int)
        for _, r in sub_a.iterrows():
            s = max(0, int(r["onset_frame"]))
            e = min(n_frames - 1, int(r["end_frame"]))
            if e >= s:
                mask_a[s : e + 1] = 1
        for _, r in sub_b.iterrows():
            s = max(0, int(r["onset_frame"]))
            e = min(n_frames - 1, int(r["end_frame"]))
            if e >= s:
                mask_b[s : e + 1] = 1

        pooled_a.append(mask_a)
        pooled_b.append(mask_b)

        ev_a = [(int(r["onset_frame"]), str(r["hazard_class"])) for _, r in sub_a.iterrows()]
        ev_b = [(int(r["onset_frame"]), str(r["hazard_class"])) for _, r in sub_b.iterrows()]
        matches, un_a, un_b = match_events_greedy(ev_a, ev_b, tolerance_frames=tolerance_frames, require_same_class=True)

        tp = len(matches)
        total_tp += tp
        total_a += len(ev_a)
        total_b += len(ev_b)
        onset_diffs.extend([d for _, _, d in matches])

        prec = tp / len(ev_a) if len(ev_a) else (1.0 if len(ev_b) == 0 else 0.0)
        rec = tp / len(ev_b) if len(ev_b) else (1.0 if len(ev_a) == 0 else 0.0)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_clip[cid] = {
            "num_frames": n_frames,
            "n_events_a": len(ev_a),
            "n_events_b": len(ev_b),
            "matched_tp": tp,
            "event_f1": round(f1, 4),
            "frame_kappa": round(cohen_kappa_binary(mask_a, mask_b), 4),
        }

    all_a = np.concatenate(pooled_a) if pooled_a else np.array([], dtype=int)
    all_b = np.concatenate(pooled_b) if pooled_b else np.array([], dtype=int)

    overall_kappa = cohen_kappa_binary(all_a, all_b)
    overall_prec = total_tp / total_a if total_a else (1.0 if total_b == 0 else 0.0)
    overall_rec = total_tp / total_b if total_b else (1.0 if total_a == 0 else 0.0)
    overall_f1 = (2 * overall_prec * overall_rec / (overall_prec + overall_rec)) if (overall_prec + overall_rec) > 0 else 0.0

    return {
        "clips_evaluated": len(clips),
        "total_frames_evaluated": int(len(all_a)),
        "tolerance_frames": tolerance_frames,
        "pooled_frame_cohen_kappa": round(overall_kappa, 4),
        "event_counts": {"annotator_a": total_a, "annotator_b": total_b, "matched": total_tp},
        "event_precision_b_ref": round(overall_prec, 4),
        "event_recall_b_ref": round(overall_rec, 4),
        "event_f1": round(overall_f1, 4),
        "matched_onset_mae_frames": round(float(np.mean(onset_diffs)), 3) if onset_diffs else None,
        "per_clip": per_clip,
    }


def main():
    ap = argparse.ArgumentParser(description="Compute inter-annotator Cohen's kappa for SightLine hazard labels.")
    ap.add_argument("--ann-a", required=True, help="CSV file from Annotator A")
    ap.add_argument("--ann-b", required=True, help="CSV file from Annotator B")
    ap.add_argument("--tolerance-frames", type=int, default=15, help="Max onset frame diff for event matching")
    ap.add_argument("--out-json", required=False, help="Path to save agreement JSON report")
    args = ap.parse_args()

    df_a = pd.read_csv(args.ann_a)
    df_b = pd.read_csv(args.ann_b)
    res = evaluate_agreement(df_a, df_b, tolerance_frames=args.tolerance_frames)

    print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Saved agreement report to {args.out_json}")


if __name__ == "__main__":
    main()
