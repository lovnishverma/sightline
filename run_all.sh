#!/usr/bin/env bash
set -euo pipefail

echo "=== SightLine Full Reproducible Pipeline (Seed 42) ==="
python -m pytest tests/test_algorithm1.py tests/test_audio_queue.py tests/test_20_scenarios.py tests/test_annotations_kappa.py tests/test_baselines.py tests/test_fast_equivalence.py -v
python -u scripts/download_real_datasets.py --local-only
python -u scripts/build_real_feature_cache.py
python -u scripts/run_real_experiments.py
python -u scripts/run_synthetic_sanity.py
python -u scripts/run_live_gpu_scheduler.py
python -u scripts/measure_camera_noise_and_latency.py
python -u scripts/bench_cpu_latency.py
python -u scripts/bench_audio_preemption.py
python -u scripts/build_paper_tables.py
python -u scripts/generate_paper_figures.py
python -u scripts/verify_ledger.py
(cd submission_package && tectonic SightLine_Submission_Final.tex)
cp -f submission_package/SightLine_Submission_Final.pdf paper/SightLine.pdf
echo "=== Completed cleanly & ledger verified. Outputs: submission_package/SightLine_Submission_Final.pdf & paper/SightLine.pdf ==="
