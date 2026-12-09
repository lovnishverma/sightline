"""Unit tests for Cohen's kappa computation and two-annotator annotation merging."""

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.compute_kappa import cohen_kappa_binary, evaluate_agreement
from scripts.merge_annotations import merge_annotations


def test_perfect_agreement_kappa():
    y = [0, 0, 1, 1, 1, 0]
    import numpy as np
    assert abs(cohen_kappa_binary(np.array(y), np.array(y)) - 1.0) < 1e-9


def test_agreement_and_merge_pipeline():
    df_a = pd.DataFrame([
        {"clip_id": "c1", "annotator_id": "A", "fps": 30.0, "num_frames": 300, "event_id": "e1", "onset_frame": 30, "end_frame": 90, "hazard_class": "vehicle_approach", "severity": "critical", "notes": ""},
        {"clip_id": "c1", "annotator_id": "A", "fps": 30.0, "num_frames": 300, "event_id": "e2", "onset_frame": 180, "end_frame": 210, "hazard_class": "drop_stairs_curb", "severity": "moderate", "notes": ""},
        {"clip_id": "c2", "annotator_id": "A", "fps": 30.0, "num_frames": 150, "event_id": "NONE", "onset_frame": -1, "end_frame": -1, "hazard_class": "none", "severity": "informational", "notes": ""},
    ])
    df_b = pd.DataFrame([
        {"clip_id": "c1", "annotator_id": "B", "fps": 30.0, "num_frames": 300, "event_id": "b1", "onset_frame": 36, "end_frame": 88, "hazard_class": "vehicle_approach", "severity": "critical", "notes": ""},
        {"clip_id": "c2", "annotator_id": "B", "fps": 30.0, "num_frames": 150, "event_id": "NONE", "onset_frame": -1, "end_frame": -1, "hazard_class": "none", "severity": "informational", "notes": ""},
    ])

    agr = evaluate_agreement(df_a, df_b, tolerance_frames=15)
    assert agr["event_counts"]["matched"] == 1
    assert 0.5 < agr["pooled_frame_cohen_kappa"] < 0.9

    merged = merge_annotations(df_a, df_b, tolerance_frames=15)
    assert len(merged) == 3
    row0 = merged.iloc[0]
    assert row0["onset_frame"] == 30  # earliest onset preserved
    assert row0["end_frame"] == 90    # union end preserved
    assert row0["provenance"] == "consensus_pair"
    assert merged.iloc[1]["provenance"] == "needs_adjudication_a_only"
    assert merged.iloc[2]["provenance"] == "consensus_negative"
