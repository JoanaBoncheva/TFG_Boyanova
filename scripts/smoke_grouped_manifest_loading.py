"""Smoke-test grouped manifest loading without training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_manifest_loader import (  # noqa: E402
    load_arrays_from_manifest,
    load_grouped_manifest,
)
from parteclasica.grouped_splits import validate_group_split  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=str(REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"),
    )
    parser.add_argument("--target-size", type=int, default=128)
    parser.add_argument("--sample-per-split", type=int, default=3)
    parser.add_argument("--load-all", action="store_true")
    args = parser.parse_args()

    manifest = load_grouped_manifest(args.manifest)
    validation_df = manifest.copy()
    validation_df["matched"] = True
    validation = validate_group_split(validation_df, "split")

    print(f"Manifest: {args.manifest}")
    print(f"Rows: {len(manifest)}")
    print(f"Split counts: {validation['split_counts']}")
    print(f"Class counts: {validation['class_counts']}")
    print(f"Group counts: {validation['group_counts']}")
    print(f"Crossed groups: {len(validation['crossed_groups'])}")
    print(f"Test-crossed groups: {len(validation['test_crossed_groups'])}")

    if validation["crossed_groups"]:
        raise RuntimeError("Grouped manifest has crossed groups; refusing smoke load.")

    if args.load_all:
        sample_df = manifest
        print("Loading all images because --load-all was requested.")
    else:
        sample_df = (
            manifest.groupby("split", group_keys=False)
            .head(args.sample_per_split)
            .reset_index(drop=True)
        )
        print(f"Loading sample only: {len(sample_df)} images.")

    X, y, metadata = load_arrays_from_manifest(sample_df, target_size=args.target_size)
    print(f"Loaded X shape: {X.shape}")
    print(f"Loaded y shape: {y.shape}")
    print(f"Loaded metadata rows: {len(metadata)}")
    print(f"Sample class counts: {dict(zip(*np.unique(y, return_counts=True)))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
