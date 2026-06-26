"""Audit external/principal lesion segmentation inputs without copying raw data.

The default run inventories:

- external Mendeley malignant images, which normally have no masks yet;
- principal project originals/masks under ``segmentacion_resultados`` using the
  official grouped split, so future segmentation training can use train/val
  explicitly and keep test reserved.

Outputs are derived manifests only: paths, hashes, dimensions, mask statistics
and correspondence status. No raw image or mask file is copied into the repo.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile, ImageOps


ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXTERNAL_ROOT = Path("/home/boyanova/joana/servidor/Datos/malignant_lesions_foraug")
DEFAULT_SEGMENTATION_ROOT = Path("/home/boyanova/joana/servidor/Datos/segmentacion_resultados")
DEFAULT_SPLIT_PATH = REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs" / "auditoria" / "diagnostics_external_segmentation"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_EXTENSIONS = IMAGE_EXTENSIONS
MASK_THRESHOLD = 10

MANIFEST_COLUMNS = [
    "row_id",
    "source_dataset",
    "case_id",
    "split",
    "label",
    "stage",
    "group_id",
    "split_source",
    "external_label_semantics",
    "image_path",
    "image_relpath",
    "image_filename",
    "image_extension",
    "image_exists",
    "image_read_error",
    "image_format",
    "image_mode",
    "image_channels",
    "image_width",
    "image_height",
    "image_bytes",
    "image_sha256",
    "image_sha256_duplicate_count",
    "image_filename_duplicate_count",
    "mask_path",
    "mask_relpath",
    "mask_filename",
    "mask_extension",
    "mask_exists",
    "mask_read_error",
    "mask_format",
    "mask_mode",
    "mask_channels",
    "mask_width",
    "mask_height",
    "mask_bytes",
    "mask_sha256",
    "mask_sha256_duplicate_count",
    "mask_area_px",
    "mask_area_fraction",
    "mask_empty",
    "mask_kind",
    "mask_unique_values_limited",
    "dimensions_match",
    "overlay_path",
    "overlay_exists",
    "match_status",
    "notes",
]


def natural_key(value: str | Path) -> list[Any]:
    text = Path(value).name if isinstance(value, Path) else str(value)
    parts: list[Any] = []
    token = ""
    for char in text:
        if char.isdigit():
            token += char
        else:
            if token:
                parts.append(int(token))
                token = ""
            parts.append(char.lower())
    if token:
        parts.append(int(token))
    return parts


def relpath(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def channel_count(mode: str) -> int:
    try:
        return len(Image.new(mode, (1, 1)).getbands())
    except Exception:  # noqa: BLE001
        return 0


def discover_files(root: Path | None, extensions: set[str]) -> list[Path]:
    if root is None or not root.exists():
        return []
    return sorted(
        [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in extensions],
        key=lambda path: natural_key(str(path.relative_to(root))),
    )


def normalized_id(text: str) -> str:
    text = Path(text).stem.lower()
    text = re.sub(r"(_|-)?(mask|mascara|seg|segmentation|overlay)$", "", text)
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text


def build_mask_index(mask_root: Path | None) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for path in discover_files(mask_root, MASK_EXTENSIONS):
        index[normalized_id(path.stem)].append(path)
    return {key: sorted(paths, key=natural_key) for key, paths in index.items()}


def find_external_mask(image_path: Path, mask_index: dict[str, list[Path]]) -> tuple[Path | None, str]:
    if not mask_index:
        return None, "mask_root_not_provided"
    key = normalized_id(image_path.stem)
    matches = mask_index.get(key, [])
    if len(matches) == 1:
        return matches[0], "mask_matched_by_normalized_stem"
    if len(matches) > 1:
        return matches[0], f"ambiguous_mask_matches={len(matches)}; selected_first_natural_sort"
    return None, "missing_mask_match"


def segmentation_dir_candidates(ref: str) -> list[str]:
    candidates: list[str] = []

    def add(value: str) -> None:
        value = value.strip()
        if value and value not in candidates:
            candidates.append(value)

    add(ref)
    if ref.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
        add(ref.rsplit(".", 1)[0])
    if ref.endswith("_seg"):
        add(ref[: -len("_seg")])
    for value in list(candidates):
        if value.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
            add(value.rsplit(".", 1)[0])
        if value.endswith("_seg"):
            add(value[: -len("_seg")])
    return candidates


def resolve_segmentation_case_dir(segmentation_root: Path, ref: str) -> Path:
    for candidate in segmentation_dir_candidates(ref):
        direct = segmentation_root / candidate
        if direct.exists():
            return direct
    if segmentation_root.exists():
        lookup = {path.name.lower(): path for path in segmentation_root.iterdir() if path.is_dir()}
        for candidate in segmentation_dir_candidates(ref):
            match = lookup.get(candidate.lower())
            if match is not None:
                return match
    return segmentation_root / ref


def load_split_rows(split_path: Path) -> list[dict[str, str]]:
    with split_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def image_stats(path: Path | None, *, is_mask: bool, mask_threshold: int) -> dict[str, Any]:
    prefix = "mask" if is_mask else "image"
    empty_stats: dict[str, Any] = {
        f"{prefix}_exists": bool(path and path.exists()),
        f"{prefix}_read_error": "",
        f"{prefix}_format": "",
        f"{prefix}_mode": "",
        f"{prefix}_channels": "",
        f"{prefix}_width": "",
        f"{prefix}_height": "",
        f"{prefix}_bytes": "",
        f"{prefix}_sha256": "",
    }
    if is_mask:
        empty_stats.update(
            {
                "mask_area_px": "",
                "mask_area_fraction": "",
                "mask_empty": "",
                "mask_kind": "",
                "mask_unique_values_limited": "",
            }
        )
    if path is None or not path.exists():
        return empty_stats

    empty_stats[f"{prefix}_bytes"] = path.stat().st_size
    empty_stats[f"{prefix}_sha256"] = sha256_file(path)
    try:
        with Image.open(path) as img:
            fmt = img.format or ""
            mode = img.mode
            img = ImageOps.exif_transpose(img)
            empty_stats.update(
                {
                    f"{prefix}_format": fmt,
                    f"{prefix}_mode": mode,
                    f"{prefix}_channels": channel_count(mode),
                    f"{prefix}_width": int(img.width),
                    f"{prefix}_height": int(img.height),
                }
            )
            if is_mask:
                gray = np.asarray(img.convert("L"))
                positive = gray > mask_threshold
                area = int(positive.sum())
                unique_values = np.unique(gray)
                if len(unique_values) <= 16:
                    unique_repr = "|".join(str(int(x)) for x in unique_values.tolist())
                else:
                    unique_repr = f"n_unique={len(unique_values)};min={int(gray.min())};max={int(gray.max())}"
                if area == 0:
                    kind = "empty"
                elif len(unique_values) <= 3:
                    kind = "binary_or_near_binary"
                else:
                    kind = "grayscale_or_rgb_mask"
                empty_stats.update(
                    {
                        "mask_area_px": area,
                        "mask_area_fraction": float(area / positive.size) if positive.size else "",
                        "mask_empty": area == 0,
                        "mask_kind": kind,
                        "mask_unique_values_limited": unique_repr,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        empty_stats[f"{prefix}_read_error"] = repr(exc)
    return empty_stats


def base_row(
    *,
    source_dataset: str,
    case_id: str,
    image_path: Path | None,
    mask_path: Path | None,
    overlay_path: Path | None,
    split: str = "",
    label: str = "",
    stage: str = "",
    group_id: str = "",
    split_source: str = "",
    external_label_semantics: str = "",
    mask_threshold: int,
    notes: str,
) -> dict[str, Any]:
    image = image_stats(image_path, is_mask=False, mask_threshold=mask_threshold)
    mask = image_stats(mask_path, is_mask=True, mask_threshold=mask_threshold)
    image_w = image.get("image_width")
    image_h = image.get("image_height")
    mask_w = mask.get("mask_width")
    mask_h = mask.get("mask_height")
    dimensions_match = bool(image_w and image_h and mask_w and mask_h and image_w == mask_w and image_h == mask_h)

    status = []
    if not image.get("image_exists"):
        status.append("missing_image")
    elif image.get("image_read_error"):
        status.append("image_read_error")
    else:
        status.append("image_ok")
    if mask_path is None:
        status.append("mask_not_provided")
    elif not mask.get("mask_exists"):
        status.append("missing_mask")
    elif mask.get("mask_read_error"):
        status.append("mask_read_error")
    elif mask.get("mask_empty") is True:
        status.append("empty_mask")
    else:
        status.append("mask_ok")
    if mask_path is not None and image.get("image_exists") and mask.get("mask_exists") and not dimensions_match:
        status.append("dimension_mismatch")
    if overlay_path is not None and not overlay_path.exists():
        status.append("missing_overlay")

    row = {
        "row_id": "",
        "source_dataset": source_dataset,
        "case_id": case_id,
        "split": split,
        "label": label,
        "stage": stage,
        "group_id": group_id,
        "split_source": split_source,
        "external_label_semantics": external_label_semantics,
        "image_path": str(image_path) if image_path else "",
        "image_relpath": relpath(image_path),
        "image_filename": image_path.name if image_path else "",
        "image_extension": image_path.suffix.lower() if image_path else "",
        "image_sha256_duplicate_count": "",
        "image_filename_duplicate_count": "",
        "mask_path": str(mask_path) if mask_path else "",
        "mask_relpath": relpath(mask_path),
        "mask_filename": mask_path.name if mask_path else "",
        "mask_extension": mask_path.suffix.lower() if mask_path else "",
        "mask_sha256_duplicate_count": "",
        "dimensions_match": dimensions_match,
        "overlay_path": str(overlay_path) if overlay_path else "",
        "overlay_exists": bool(overlay_path and overlay_path.exists()),
        "match_status": ";".join(status),
        "notes": notes,
    }
    row.update(image)
    row.update(mask)
    return row


def external_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    mask_index = build_mask_index(args.mask_root)
    rows: list[dict[str, Any]] = []
    for image_path in discover_files(args.image_root, IMAGE_EXTENSIONS):
        mask_path, note = find_external_mask(image_path, mask_index)
        rows.append(
            base_row(
                source_dataset="external_malignant_lesions_foraug",
                case_id=image_path.stem,
                image_path=image_path,
                mask_path=mask_path,
                overlay_path=None,
                external_label_semantics="malignant_not_equivalent_to_advanced",
                mask_threshold=args.mask_threshold,
                notes=(
                    f"{note}; external images are not labelled as project advanced/non-advanced; "
                    "do not mix as classification ROI without separate audit"
                ),
            )
        )
    return rows


def principal_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.no_principal:
        return []
    if not args.segmentation_root.exists() or not args.split_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for split_row in load_split_rows(args.split_path):
        ref = str(split_row.get("ref", "")).strip()
        case_dir = resolve_segmentation_case_dir(args.segmentation_root, ref)
        rows.append(
            base_row(
                source_dataset="principal_segmentation_resultados",
                case_id=ref,
                image_path=case_dir / "original.jpg",
                mask_path=case_dir / "mask.jpg",
                overlay_path=case_dir / "overlay.jpg",
                split=str(split_row.get("split", "")).strip().lower(),
                label=str(split_row.get("label", "")),
                stage=str(split_row.get("stage", "")),
                group_id=str(split_row.get("group_id", "")),
                split_source=relpath(args.split_path),
                mask_threshold=args.mask_threshold,
                notes=(
                    "principal segmentation source; grouped_split official split preserved; "
                    "test rows are audit-only and must not tune segmentation"
                ),
            )
        )
    return rows


def add_duplicate_counts(rows: list[dict[str, Any]]) -> None:
    image_sha = Counter(row["image_sha256"] for row in rows if row.get("image_sha256"))
    image_name = Counter(
        row["image_filename"].lower()
        for row in rows
        if row.get("image_filename") and row.get("source_dataset") == "external_malignant_lesions_foraug"
    )
    mask_sha = Counter(row["mask_sha256"] for row in rows if row.get("mask_sha256"))
    for row in rows:
        row["image_sha256_duplicate_count"] = image_sha.get(row.get("image_sha256", ""), 0)
        if row.get("source_dataset") == "external_malignant_lesions_foraug":
            row["image_filename_duplicate_count"] = image_name.get(str(row.get("image_filename", "")).lower(), 0)
        else:
            row["image_filename_duplicate_count"] = ""
        row["mask_sha256_duplicate_count"] = mask_sha.get(row.get("mask_sha256", ""), 0)


def duplicate_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("image_sha256"):
            groups[("image_sha256", str(row["image_sha256"]))].append(row)
        if row.get("image_filename") and row.get("source_dataset") == "external_malignant_lesions_foraug":
            groups[("image_filename", str(row["image_filename"]).lower())].append(row)
        if row.get("mask_sha256"):
            groups[("mask_sha256", str(row["mask_sha256"]))].append(row)

    records: list[dict[str, Any]] = []
    for (kind, key), values in sorted(groups.items()):
        if len(values) < 2:
            continue
        records.append(
            {
                "duplicate_type": kind,
                "duplicate_key": key,
                "count": len(values),
                "source_datasets": "|".join(sorted({str(v["source_dataset"]) for v in values})),
                "case_ids": "|".join(str(v["case_id"]) for v in values),
                "paths": "|".join(str(v["image_path"] if kind != "mask_sha256" else v["mask_path"]) for v in values),
            }
        )
    return records


def split_leakage_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    group_to_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.get("source_dataset") != "principal_segmentation_resultados":
            continue
        group_id = str(row.get("group_id", ""))
        split = str(row.get("split", ""))
        if group_id and split:
            group_to_splits[group_id].add(split)
    crossed = {group: sorted(splits) for group, splits in group_to_splits.items() if len(splits) > 1}
    return {
        "crossed_group_count": len(crossed),
        "crossed_groups_preview": dict(list(sorted(crossed.items()))[:10]),
    }


def count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row.get(key, "")) for row in rows).items()))


def build_summary(rows: list[dict[str, Any]], duplicate_rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    by_source: dict[str, dict[str, Any]] = {}
    for source in sorted({str(row["source_dataset"]) for row in rows}):
        subset = [row for row in rows if row["source_dataset"] == source]
        by_source[source] = {
            "rows": len(subset),
            "images_present": sum(bool(row["image_exists"]) for row in subset),
            "image_read_errors": sum(bool(row["image_read_error"]) for row in subset),
            "masks_present": sum(bool(row["mask_exists"]) for row in subset),
            "masks_missing_or_not_provided": sum(not bool(row["mask_exists"]) for row in subset),
            "mask_read_errors": sum(bool(row["mask_read_error"]) for row in subset),
            "empty_masks": sum(str(row["mask_empty"]) == "True" for row in subset),
            "dimension_mismatches": sum(str(row["dimensions_match"]) == "False" and bool(row["mask_exists"]) for row in subset),
            "image_extensions": count_by(subset, "image_extension"),
            "image_modes": count_by(subset, "image_mode"),
            "mask_modes": count_by(subset, "mask_mode"),
            "splits": count_by(subset, "split"),
        }
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "repo_root": str(REPO_ROOT),
        "image_root": str(args.image_root),
        "mask_root": str(args.mask_root) if args.mask_root else "",
        "segmentation_root": str(args.segmentation_root),
        "split_path": relpath(args.split_path),
        "mask_threshold": args.mask_threshold,
        "total_rows": len(rows),
        "by_source": by_source,
        "duplicate_record_count": len(duplicate_rows),
        "duplicates_by_type": dict(sorted(Counter(row["duplicate_type"] for row in duplicate_rows).items())),
        "principal_group_leakage_check": split_leakage_summary(rows),
        "anti_leakage": (
            "This audit does not train, tune, copy raw data, use DenseNet test results, "
            "or convert external malignant labels into advanced/non-advanced labels."
        ),
    }


def write_csv(rows: list[dict[str, Any]], path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_EXTERNAL_ROOT)
    parser.add_argument("--mask-root", type=Path, default=None)
    parser.add_argument("--segmentation-root", type=Path, default=DEFAULT_SEGMENTATION_ROOT)
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest-name", default="external_segmentation_manifest.csv")
    parser.add_argument("--duplicates-name", default="external_segmentation_duplicates.csv")
    parser.add_argument("--summary-name", default="external_segmentation_summary.json")
    parser.add_argument("--mask-threshold", type=int, default=MASK_THRESHOLD)
    parser.add_argument("--no-principal", action="store_true", help="Only audit the external image root.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image_root.exists():
        raise FileNotFoundError(f"External image root not found: {args.image_root}")

    rows = external_rows(args) + principal_rows(args)
    rows = sorted(rows, key=lambda row: (str(row["source_dataset"]), natural_key(str(row["case_id"]))))
    add_duplicate_counts(rows)
    for idx, row in enumerate(rows):
        row["row_id"] = idx

    duplicate_rows = duplicate_records(rows)
    summary = build_summary(rows, duplicate_rows, args)

    manifest_path = args.output_dir / args.manifest_name
    duplicates_path = args.output_dir / args.duplicates_name
    summary_path = args.output_dir / args.summary_name

    write_csv(rows, manifest_path, MANIFEST_COLUMNS)
    write_csv(
        duplicate_rows,
        duplicates_path,
        ["duplicate_type", "duplicate_key", "count", "source_datasets", "case_ids", "paths"],
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
