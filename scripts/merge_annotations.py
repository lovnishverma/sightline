"""
Merge two independent hazard annotation CSV files (plus optional adjudicator overrides)
into a unified consensus ground-truth CSV for SightLine evaluation.
"""

import argparse
import os
import sys
from typing import Dict, List

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.compute_kappa import match_events_greedy


def merge_annotations(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    tolerance_frames: int = 15,
    df_adj: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Merge matched pairs by taking the more conservative (earlier) hazard onset
    and the union end frame, while logging unmatched single-annotator events
    or applying explicit adjudicator decisions when provided.
    """
    adj_clips = set(df_adj["clip_id"]) if df_adj is not None and not df_adj.empty else set()
    clips = sorted(set(df_a["clip_id"]).union(set(df_b["clip_id"])).union(adj_clips))

    merged_rows: List[Dict] = []

    for cid in clips:
        if cid in adj_clips:
            sub_adj = df_adj[df_adj["clip_id"] == cid]
            for idx, r in sub_adj.iterrows():
                merged_rows.append({
                    "clip_id": cid,
                    "fps": float(r["fps"]),
                    "num_frames": int(r["num_frames"]),
                    "event_id": str(r.get("event_id", f"adj_{idx}")),
                    "onset_frame": int(r["onset_frame"]),
                    "end_frame": int(r["end_frame"]),
                    "hazard_class": str(r["hazard_class"]),
                    "severity": str(r["severity"]),
                    "provenance": "adjudicated",
                })
            continue

        sub_a_all = df_a[df_a["clip_id"] == cid]
        sub_b_all = df_b[df_b["clip_id"] == cid]
        fps = float(sub_a_all["fps"].iloc[0]) if not sub_a_all.empty else float(sub_b_all["fps"].iloc[0])
        num_frames = int(max(list(sub_a_all["num_frames"]) + list(sub_b_all["num_frames"])))

        ev_a_rows = sub_a_all[(sub_a_all["hazard_class"] != "none") & (sub_a_all["onset_frame"] >= 0)].reset_index(drop=True)
        ev_b_rows = sub_b_all[(sub_b_all["hazard_class"] != "none") & (sub_b_all["onset_frame"] >= 0)].reset_index(drop=True)

        if ev_a_rows.empty and ev_b_rows.empty:
            merged_rows.append({
                "clip_id": cid,
                "fps": fps,
                "num_frames": num_frames,
                "event_id": "NONE",
                "onset_frame": -1,
                "end_frame": -1,
                "hazard_class": "none",
                "severity": "informational",
                "provenance": "consensus_negative",
            })
            continue

        ev_a = [(int(r["onset_frame"]), str(r["hazard_class"])) for _, r in ev_a_rows.iterrows()]
        ev_b = [(int(r["onset_frame"]), str(r["hazard_class"])) for _, r in ev_b_rows.iterrows()]
        matches, un_a, un_b = match_events_greedy(ev_a, ev_b, tolerance_frames=tolerance_frames, require_same_class=True)

        ev_counter = 1
        for ia, ib, _ in matches:
            ra = ev_a_rows.iloc[ia]
            rb = ev_b_rows.iloc[ib]
            onset = min(int(ra["onset_frame"]), int(rb["onset_frame"]))
            end = max(int(ra["end_frame"]), int(rb["end_frame"]))
            sev_rank = {"critical": 2, "moderate": 1, "informational": 0}
            sev = ra["severity"] if sev_rank.get(ra["severity"], 0) >= sev_rank.get(rb["severity"], 0) else rb["severity"]
            merged_rows.append({
                "clip_id": cid,
                "fps": fps,
                "num_frames": num_frames,
                "event_id": f"ev_{ev_counter:02d}",
                "onset_frame": onset,
                "end_frame": end,
                "hazard_class": str(ra["hazard_class"]),
                "severity": str(sev),
                "provenance": "consensus_pair",
            })
            ev_counter += 1

        for ia in un_a:
            ra = ev_a_rows.iloc[ia]
            merged_rows.append({
                "clip_id": cid,
                "fps": fps,
                "num_frames": num_frames,
                "event_id": f"ev_{ev_counter:02d}",
                "onset_frame": int(ra["onset_frame"]),
                "end_frame": int(ra["end_frame"]),
                "hazard_class": str(ra["hazard_class"]),
                "severity": str(ra["severity"]),
                "provenance": "needs_adjudication_a_only",
            })
            ev_counter += 1

        for ib in un_b:
            rb = ev_b_rows.iloc[ib]
            merged_rows.append({
                "clip_id": cid,
                "fps": fps,
                "num_frames": num_frames,
                "event_id": f"ev_{ev_counter:02d}",
                "onset_frame": int(rb["onset_frame"]),
                "end_frame": int(rb["end_frame"]),
                "hazard_class": str(rb["hazard_class"]),
                "severity": str(rb["severity"]),
                "provenance": "needs_adjudication_b_only",
            })
            ev_counter += 1

    return pd.DataFrame(merged_rows)


def main():
    ap = argparse.ArgumentParser(description="Merge two-annotator SightLine hazard CSV files.")
    ap.add_argument("--ann-a", required=True)
    ap.add_argument("--ann-b", required=True)
    ap.add_argument("--adjudication", required=False, default=None)
    ap.add_argument("--tolerance-frames", type=int, default=15)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    df_a = pd.read_csv(args.ann_a)
    df_b = pd.read_csv(args.ann_b)
    df_adj = pd.read_csv(args.adjudication) if args.adjudication else None
    merged = merge_annotations(df_a, df_b, tolerance_frames=args.tolerance_frames, df_adj=df_adj)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    merged.to_csv(args.out_csv, index=False)
    print(f"Merged {len(merged)} rows -> {args.out_csv}")
    print(merged["provenance"].value_counts().to_dict())


if __name__ == "__main__":
    main()
