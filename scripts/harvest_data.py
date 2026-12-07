#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Data Lake Harvesting CLI for SymplDiff Foundation (OASIS-1/3, IXI, ABIDE, HCP).

Usage:
  python scripts/harvest_data.py --output-dir ./data/clinical_lake --cohorts ixi oasis abide --max-scans 100
"""

import argparse
from pathlib import Path
from sympldiff.data.harvest import run_full_data_harvest, COHORT_REGISTRY


def main():
    parser = argparse.ArgumentParser(
        description="Harvest and preprocess open multi-center clinical MRI scans for SymplNet Foundation training."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./data/clinical_lake",
        help="Root directory where raw and processed cohorts will be stored."
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=["ixi", "oasis", "abide"],
        choices=list(COHORT_REGISTRY.keys()) + ["oasis", "all"],
        help="Cohorts to harvest: ixi, oasis, abide, hcp, or all."
    )
    parser.add_argument(
        "--max-scans",
        type=int,
        default=50,
        help="Maximum scans to harvest per cohort (set high for full 3,000+ scan lake)."
    )
    parser.add_argument(
        "--target-shape",
        nargs=3,
        type=int,
        default=[128, 128, 128],
        help="Target 3D grid shape (D H W) for conformal resampling."
    )

    args = parser.parse_args()

    selected_cohorts = args.cohorts
    if "all" in selected_cohorts:
        selected_cohorts = ["ixi", "oasis", "abide", "hcp"]

    print("================================================================")
    print("SYMPLDIFF FOUNDATION: CLINICAL DATA LAKE HARVESTER")
    print(f"Destination: {args.output_dir}")
    print(f"Cohorts: {selected_cohorts}")
    print(f"Max scans per cohort: {args.max_scans}")
    print(f"Target grid: {tuple(args.target_shape)}")
    print("================================================================")

    manifest = run_full_data_harvest(
        root_data_dir=Path(args.output_dir),
        cohorts=selected_cohorts,
        max_scans_per_cohort=args.max_scans,
        target_shape=tuple(args.target_shape)
    )

    print("\nSummary:")
    for cohort, count in manifest["cohorts"].items():
        print(f"  - {cohort.upper()}: {count} scans processed")
    print(f"Total clinical scans ready: {manifest['total_scans']}")


if __name__ == "__main__":
    main()
