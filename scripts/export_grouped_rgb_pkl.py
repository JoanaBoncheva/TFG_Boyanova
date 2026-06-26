"""Export official grouped RGB ROIs to lightweight pickle files for Colab.

The output mirrors the old ``pkl_data_rgb_128128`` convention, but uses the
current grouped manifest and grouped ROI preprocessing. It is intended for
Colab runs where copying the full image tree is slower or more brittle than
uploading preprocessed arrays.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_manifest_loader import load_grouped_manifest, load_image_from_path  # noqa: E402


DEFAULT_MANIFEST = REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "cuantica" / "grouped_rgb_pkl_128"
SPLITS = ("train", "val", "test")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--limit-per-split", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


def dump_pickle(path: Path, payload: Any) -> None:
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def export_split(frame: pd.DataFrame, split: str, output_root: Path, image_size: int) -> dict[str, Any]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    refs: list[str] = []
    group_ids: list[str] = []
    stages: list[int] = []
    rows: list[dict[str, Any]] = []

    for split_index, row in frame.reset_index(drop=True).iterrows():
        image = load_image_from_path(row["img_path"], target_size=image_size).astype(np.float32)
        images.append(image)
        labels.append(int(row["label"]))
        refs.append(str(row.get("ref", row.get("filename", split_index))))
        group_ids.append(str(row["group_id"]))
        stages.append(int(row["stage"]))
        rows.append(
            {
                "split": split,
                "split_index": int(split_index),
                "ref": refs[-1],
                "filename": str(row.get("filename", "")),
                "label": labels[-1],
                "stage": stages[-1],
                "group_id": group_ids[-1],
                "img_path": str(row["img_path"]),
            }
        )

    split_dir = output_root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    dump_pickle(split_dir / f"{split}_imgs.pkl", np.asarray(images, dtype=np.float32))
    dump_pickle(split_dir / f"{split}_labels.pkl", np.asarray(labels, dtype=np.int64))
    dump_pickle(split_dir / f"{split}_refs.pkl", refs)
    dump_pickle(split_dir / f"{split}_group_ids.pkl", group_ids)
    dump_pickle(split_dir / f"{split}_stages.pkl", np.asarray(stages, dtype=np.int64))
    pd.DataFrame(rows).to_csv(split_dir / f"{split}_manifest.csv", index=False)
    return {"split": split, "n": len(labels), "class_counts": pd.Series(labels).value_counts().sort_index().to_dict()}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.image_size < 2:
        raise SystemExit("--image-size must be >= 2")
    protected = [args.output_root / "config.json", args.output_root / "summary.json"]
    if not args.overwrite and any(path.exists() for path in protected):
        raise SystemExit(f"Output metadata already exists in {args.output_root}; use --overwrite or a new output root.")

    manifest = load_grouped_manifest(args.manifest)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for split in SPLITS:
        frame = manifest[manifest["split"].astype(str).str.lower() == split].copy()
        if args.limit_per_split > 0:
            frame = frame.head(args.limit_per_split)
        summary.append(export_split(frame, split, args.output_root, args.image_size))

    pd.concat(
        [pd.read_csv(args.output_root / split / f"{split}_manifest.csv") for split in SPLITS],
        ignore_index=True,
        sort=False,
    ).to_csv(args.output_root / "grouped_rgb_manifest.csv", index=False)
    write_json(
        args.output_root / "config.json",
        {
            "script": Path(__file__).name,
            "manifest": args.manifest,
            "output_root": args.output_root,
            "image_size": args.image_size,
            "limit_per_split": args.limit_per_split,
            "preprocessing": "grouped_manifest_loader.load_image_from_path RGB contrast 1.5 pad replicate Lanczos4 normalize [0,1]",
        },
    )
    write_json(args.output_root / "summary.json", {"splits": summary, "total": sum(item["n"] for item in summary)})
    print(f"Exported grouped RGB pkl to {args.output_root}")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
