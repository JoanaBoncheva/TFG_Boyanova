"""
Utilities for patient/case-aware dataset splits.

The project Excel does not expose an explicit patient id. Based on the leakage
audit, the first numeric block in ``Referencia`` is used as an inferred
patient/case group id. These helpers keep that decision explicit and testable.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


SPLIT_ORDER = ("train", "val", "test")
MANIFEST_COLUMNS = [
    "row_idx",
    "ref",
    "filename",
    "img_path",
    "stage",
    "label",
    "group_id",
    "split",
]


def normalize_string(value: object) -> str:
    """Match the lightweight normalization used in ``parteclasica.utils``."""
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    return text.lower().strip()


def clean_reference(ref: object) -> str:
    """Normalize whitespace without changing the semantic reference string."""
    return "" if ref is None else str(ref).strip().replace("\xa0", "")


def extract_group_id(ref: str) -> str:
    """
    Extract the inferred patient/case id from a clinical reference.

    The preferred id is the leading numeric block:
    ``30745-010408-300481-01`` -> ``30745``.

    If a reference does not start with digits, the fallback is the first token
    after stripping a common image extension and splitting on separators. This
    keeps unusual references grouped conservatively instead of silently dropping
    them.
    """
    text = clean_reference(ref)
    text = re.sub(r"\.(jpe?g|png|bmp|tiff?)$", "", text, flags=re.IGNORECASE)
    match = re.match(r"^\s*(\d+)", text)
    if match:
        return match.group(1)

    parts = re.split(r"[-_\s()]+", text)
    fallback = next((part for part in parts if part), text)
    return normalize_string(fallback) or "unknown_group"


def _remap_stage_to_label(stage: object) -> int | pd.NA:
    if pd.isna(stage):
        return pd.NA
    stage_int = int(stage)
    if stage_int == 1:
        return 0
    if stage_int == 2:
        return 1
    return stage_int - 1


def _optional_string(row: pd.Series, column: str) -> object:
    if column not in row or pd.isna(row[column]):
        return pd.NA
    value = row[column]
    if hasattr(value, "date"):
        return value.date().isoformat()
    return str(value)


def _index_classic_images(img_dir: Path) -> dict[str, Path]:
    if not img_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    filename_to_path: dict[str, Path] = {}
    for path in sorted(img_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        filename = path.name
        base_name = path.stem
        for key in (
            filename.lower(),
            base_name.lower(),
            normalize_string(filename),
            normalize_string(base_name),
        ):
            filename_to_path[key] = path

    return filename_to_path


def _match_classic_path(ref: str, filename_to_path: dict[str, Path]) -> tuple[Path | None, str | pd.NA]:
    keys_to_try = [
        ref.lower(),
        f"{ref}.jpg".lower(),
        normalize_string(ref),
    ]
    for key in keys_to_try:
        if key in filename_to_path:
            return filename_to_path[key], key

    clean_ref = normalize_string(ref).replace("_seg", "").replace("seg", "").strip()
    keys_retry = [
        clean_ref,
        f"{clean_ref}.jpg",
        normalize_string(clean_ref),
    ]
    for key in keys_retry:
        if key in filename_to_path:
            return filename_to_path[key], key

    return None, pd.NA


def build_metadata_table(
    img_dir: str | Path,
    excel_path: str | Path,
    target_size: int | None = None,
    use_classic_matching: bool = True,
) -> pd.DataFrame:
    """
    Build image-label metadata with the same matching policy as ``load_classic_data``.

    ``target_size`` is accepted for API symmetry with ``load_classic_data`` but
    intentionally unused: this function does not load or resize pixels.
    """
    del target_size
    if not use_classic_matching:
        raise ValueError("Only classic ROI matching is implemented for this audit.")

    img_dir = Path(img_dir)
    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    filename_to_path = _index_classic_images(img_dir)
    df = pd.read_excel(excel_path)
    records = []

    for row_idx, row in df.iterrows():
        ref = clean_reference(row["Referencia"])
        stage = row["Estadio"]
        label = _remap_stage_to_label(stage)
        img_path, matched_key = _match_classic_path(ref, filename_to_path)

        records.append(
            {
                "row_idx": int(row_idx),
                "ref": ref,
                "img_path": str(img_path) if img_path else pd.NA,
                "filename": img_path.name if img_path else pd.NA,
                "stage": int(stage) if not pd.isna(stage) else pd.NA,
                "label": int(label) if label is not pd.NA else pd.NA,
                "group_id": extract_group_id(ref),
                "sexo": _optional_string(row, "Sexo"),
                "edad": _optional_string(row, "Edad"),
                "nacimiento": _optional_string(row, "Nacimiento"),
                "hosp_clin": _optional_string(row, "Hosp/Clin"),
                "localizacion": _optional_string(row, "Localizacion"),
                "clinical_type": _optional_string(row, "Clinical_Type"),
                "matched": bool(img_path),
                "matched_key": matched_key,
            }
        )

    return pd.DataFrame.from_records(records)


def _work_frame(df: pd.DataFrame) -> pd.DataFrame:
    required = {"label", "group_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    work = df.copy()
    if "matched" in work.columns:
        work = work[work["matched"]].copy()
    work = work.dropna(subset=["label", "group_id"])
    if work.empty:
        raise ValueError("No matched rows with label/group_id are available for splitting.")
    return work


def _class_distribution(labels: Iterable[int]) -> dict[int, float]:
    values = list(labels)
    if not values:
        return {}
    counts = pd.Series(values).value_counts(normalize=True)
    return {int(label): float(prop) for label, prop in counts.items()}


def _candidate_score(
    labels: np.ndarray,
    train_pos: np.ndarray,
    val_pos: np.ndarray,
    test_pos: np.ndarray,
    train_size: float,
    val_size: float,
    test_size: float,
) -> float:
    total = len(labels)
    desired_sizes = {
        "train": train_size,
        "val": val_size,
        "test": test_size,
    }
    positions = {
        "train": train_pos,
        "val": val_pos,
        "test": test_pos,
    }
    overall_dist = _class_distribution(labels)

    score = 0.0
    for split_name, pos in positions.items():
        observed_size = len(pos) / total
        score += abs(observed_size - desired_sizes[split_name]) * 8.0

        split_dist = _class_distribution(labels[pos])
        for label, overall_prop in overall_dist.items():
            score += abs(split_dist.get(label, 0.0) - overall_prop) * 3.0

        if len(set(labels[pos])) < len(overall_dist):
            score += 5.0

    return score


def make_grouped_holdout_split(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
    n_candidates: int = 1000,
) -> tuple[list[int], list[int], list[int]]:
    """
    Create train/val/test indices with zero group overlap.

    The splitter uses repeated ``GroupShuffleSplit`` candidates. Group integrity
    is non-negotiable; class balance and target split sizes are optimized by
    scoring many valid group-preserving candidates. Exact stratification may be
    impossible when groups are large or contain mixed labels.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if not 0 < val_size < 1:
        raise ValueError("val_size must be between 0 and 1.")
    if test_size + val_size >= 1:
        raise ValueError("test_size + val_size must be lower than 1.")
    if n_candidates < 1:
        raise ValueError("n_candidates must be at least 1.")

    work = _work_frame(df)
    labels = work["label"].astype(int).to_numpy()
    groups = work["group_id"].astype(str).to_numpy()
    indices = work.index.to_numpy()
    train_size = 1.0 - test_size - val_size
    val_relative = val_size / (1.0 - test_size)

    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
    for offset in range(n_candidates):
        outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed + offset)
        dev_pos, test_pos = next(outer.split(np.zeros(len(work)), labels, groups))

        inner = GroupShuffleSplit(
            n_splits=1,
            test_size=val_relative,
            random_state=seed + n_candidates + offset,
        )
        train_rel, val_rel = next(
            inner.split(
                np.zeros(len(dev_pos)),
                labels[dev_pos],
                groups[dev_pos],
            )
        )
        train_pos = dev_pos[train_rel]
        val_pos = dev_pos[val_rel]

        score = _candidate_score(labels, train_pos, val_pos, test_pos, train_size, val_size, test_size)
        if best is None or score < best[0]:
            best = (score, train_pos, val_pos, test_pos)

    if best is None:
        raise RuntimeError("No grouped split candidate could be generated.")

    _, train_pos, val_pos, test_pos = best
    return (
        [int(idx) for idx in indices[train_pos]],
        [int(idx) for idx in indices[val_pos]],
        [int(idx) for idx in indices[test_pos]],
    )


def assign_split_column(
    df: pd.DataFrame,
    train_idx: Iterable[int],
    val_idx: Iterable[int],
    test_idx: Iterable[int],
    split_col: str = "split",
) -> pd.DataFrame:
    """Return a copy with split labels assigned to the provided dataframe indices."""
    out = df.copy()
    out[split_col] = pd.NA
    out.loc[list(train_idx), split_col] = "train"
    out.loc[list(val_idx), split_col] = "val"
    out.loc[list(test_idx), split_col] = "test"
    return out


def _ordered_splits(values: Iterable[str]) -> list[str]:
    order = {name: pos for pos, name in enumerate(SPLIT_ORDER)}
    return sorted(set(str(value) for value in values), key=lambda value: order.get(value, 99))


def validate_group_split(df: pd.DataFrame, split_col: str) -> dict[str, object]:
    """
    Validate a split manifest and summarize image/class/group counts.

    Rows with ``matched == False`` or without a split label are ignored for split
    integrity checks, but counted as unassigned.
    """
    required = {"group_id", "label", split_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    work = df.copy()
    if "matched" in work.columns:
        work = work[work["matched"]].copy()

    unassigned_count = int(work[split_col].isna().sum())
    assigned = work.dropna(subset=[split_col]).copy()

    split_counts = {
        split: int((assigned[split_col] == split).sum())
        for split in SPLIT_ORDER
    }
    class_counts: dict[str, dict[int, int]] = {}
    group_counts: dict[str, int] = {}
    for split in SPLIT_ORDER:
        part = assigned[assigned[split_col] == split]
        class_counts[split] = {
            int(label): int(count)
            for label, count in part["label"].astype(int).value_counts().sort_index().items()
        }
        group_counts[split] = int(part["group_id"].astype(str).nunique())

    crossed_groups = []
    test_crossed_groups = []
    mixed_label_groups = []
    multi_image_groups = 0
    for group_id, group_df in assigned.groupby("group_id", sort=True):
        splits = _ordered_splits(group_df[split_col].dropna().astype(str))
        labels = sorted(int(label) for label in group_df["label"].dropna().astype(int).unique())
        if len(group_df) > 1:
            multi_image_groups += 1
        if len(labels) > 1:
            mixed_label_groups.append(
                {
                    "group_id": str(group_id),
                    "n_images": int(len(group_df)),
                    "labels": labels,
                    "splits": splits,
                }
            )
        if len(splits) > 1:
            item = {
                "group_id": str(group_id),
                "n_images": int(len(group_df)),
                "splits": splits,
                "labels": labels,
            }
            crossed_groups.append(item)
            if "test" in splits:
                test_crossed_groups.append(item)

    return {
        "n_images": int(len(assigned)),
        "unassigned_count": unassigned_count,
        "split_counts": split_counts,
        "class_counts": class_counts,
        "group_counts": group_counts,
        "total_groups": int(assigned["group_id"].astype(str).nunique()),
        "multi_image_groups": int(multi_image_groups),
        "mixed_label_groups": mixed_label_groups,
        "crossed_groups": crossed_groups,
        "test_crossed_groups": test_crossed_groups,
        "has_group_leakage": bool(crossed_groups),
    }


def save_split_manifest(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a split manifest without overwriting an existing file."""
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Split manifest already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    missing = [column for column in MANIFEST_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Cannot save manifest; missing columns: {missing}")

    columns = MANIFEST_COLUMNS + [
        column
        for column in ("sexo", "edad", "nacimiento", "hosp_clin", "matched")
        if column in df.columns and column not in MANIFEST_COLUMNS
    ]
    df.loc[:, columns].to_csv(output_path, index=False)
    return output_path
