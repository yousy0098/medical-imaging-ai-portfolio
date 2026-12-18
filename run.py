"""Run each project in a separate process to isolate random seeds and training state."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ENTRY_POINTS = {
    "P01": "compare_mri_sampling_masks.py",
    "P02": "compare_cnn_and_mean_filter.py",
    "P03": "correct_mrs_frequency_phase.py",
    "P04": "compare_rss_and_cg_sense.py",
    "P05": "deblur_with_tikhonov.py",
    "P06": "evaluate_scratch_detection.py",
    "P07": "evaluate_multicoil_cnn_dc.py",
    "P08": "scratch_detection_cli.py",
    "P09": "benchmark_mrs_basis_cache.py",
    "P10": "register_volume_phase_correlation.py",
    "P11": "reconstruct_sparse_view_ct.py",
    "P12": "segment_mri_tumors.py",
}

root = Path(__file__).resolve().parent
projects = {
    p.name[:3]: p
    for p in sorted(root.glob("P??_*"))
    if p.is_dir() and p.name[:3] in ENTRY_POINTS
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", choices=[*projects, "all"])
    args, extra = parser.parse_known_args()
    if extra and args.project != "P02":
        parser.error("Only P02 accepts training arguments")
    for key, folder in projects.items():
        if args.project in ("all", key):
            (folder / "outputs").mkdir(exist_ok=True)
            print(">>>", folder.name, flush=True)
            env = dict(
                os.environ,
                PYTHONPATH=str(root),
                OPENBLAS_NUM_THREADS="1",
                PYTHONDONTWRITEBYTECODE="1",
            )
            subprocess.run(
                [sys.executable, folder / "src" / ENTRY_POINTS[key], *extra],
                cwd=folder,
                env=env,
                check=True,
            )
