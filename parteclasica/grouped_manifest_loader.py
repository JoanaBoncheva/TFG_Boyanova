"""Load grouped-split manifests without recreating train/val/test partitions."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import cv2

from parteclasica.grouped_splits import validate_group_split


REQUIRED_MANIFEST_COLUMNS = {
    "img_path",
    "label",
    "stage",
    "group_id",
    "split",
}
OPTIONAL_ID_COLUMNS = ("ref", "filename", "row_idx")
ALLOWED_SPLITS = ("train", "val", "test")
ALLOWED_LABELS = {0, 1}


def _missing_columns(columns: Iterable[str]) -> list[str]:
    return sorted(REQUIRED_MANIFEST_COLUMNS - set(columns))


def _candidate_image_dirs(manifest_path: Path) -> list[Path]:
    repo_root = Path(__file__).resolve().parents[1]
    return [
        repo_root / "parteclasica" / "classicdata_RGB",
        repo_root.parent / "classicdata_RGB",
        manifest_path.parent / "classicdata_RGB",
        Path.cwd() / "parteclasica" / "classicdata_RGB",
        Path.cwd().parent / "classicdata_RGB",
    ]


def _resolve_manifest_image_path(row: pd.Series, manifest_path: Path) -> Path | None:
    raw_path = Path(str(row["img_path"]))
    if raw_path.exists():
        return raw_path

    filename = row.get("filename", pd.NA)
    if pd.isna(filename):
        return None

    for directory in _candidate_image_dirs(manifest_path):
        candidate = directory / str(filename)
        if candidate.exists():
            return candidate

    return None


def load_grouped_manifest(manifest_path: str | Path) -> pd.DataFrame:
    """
    Read and validate a grouped split manifest.

    This function validates metadata only. It checks columns, split names, binary
    labels, image path existence and group leakage, but it does not load pixels.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Grouped manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    missing = _missing_columns(df.columns)
    if missing:
        raise ValueError(f"Grouped manifest is missing required columns: {missing}")

    df = df.copy()
    df["split"] = df["split"].astype(str).str.strip().str.lower()
    invalid_splits = sorted(set(df["split"]) - set(ALLOWED_SPLITS))
    if invalid_splits:
        raise ValueError(f"Invalid split values in manifest: {invalid_splits}")

    if df["label"].isna().any():
        raise ValueError("Manifest contains missing labels.")
    df["label"] = df["label"].astype(int)
    invalid_labels = sorted(set(df["label"]) - ALLOWED_LABELS)
    if invalid_labels:
        raise ValueError(f"Invalid labels in manifest, expected 0/1: {invalid_labels}")

    if df["stage"].isna().any():
        raise ValueError("Manifest contains missing stage values.")
    df["stage"] = df["stage"].astype(int)

    if df["group_id"].isna().any():
        raise ValueError("Manifest contains missing group_id values.")
    df["group_id"] = df["group_id"].astype(str)

    resolved_paths = []
    missing_paths = []
    for _, row in df.iterrows():
        resolved_path = _resolve_manifest_image_path(row, manifest_path)
        if resolved_path is None:
            missing_paths.append(str(row["img_path"]))
            resolved_paths.append(pd.NA)
        else:
            resolved_paths.append(str(resolved_path))

    if missing_paths:
        preview = missing_paths[:5]
        raise FileNotFoundError(
            f"{len(missing_paths)} image paths from manifest do not exist. First examples: {preview}"
        )
    df["img_path"] = resolved_paths

    validation_df = df.copy()
    validation_df["matched"] = True
    validation = validate_group_split(validation_df, "split")
    if validation["has_group_leakage"]:
        crossed = validation["crossed_groups"][:5]
        raise ValueError(f"Manifest has group leakage. First crossed groups: {crossed}")

    return df


def load_image_from_path(img_path: str | Path, target_size: int = 128) -> np.ndarray:
    """
    Load one RGB image with the same ROI preprocessing policy as ``parteclasica.utils``.

    The implementation is local to keep this manifest loader lightweight: importing
    the full historical ``utils.py`` also imports TensorBoard/TensorFlow in this
    environment, which makes smoke tests unnecessarily slow.
    """
    img = Image.open(img_path).convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(1.5)
    img_np = np.array(img)

    height, width = img_np.shape[:2]
    max_side = max(width, height)
    delta_w = max_side - width
    delta_h = max_side - height
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    img_padded = cv2.copyMakeBorder(
        img_np,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_REPLICATE,
    )
    img_resized = cv2.resize(
        img_padded,
        (target_size, target_size),
        interpolation=cv2.INTER_LANCZOS4,
    )
    return img_resized.astype(np.float32) / 255.0


def load_arrays_from_manifest(
    manifest_df: pd.DataFrame,
    target_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load images and labels in manifest order.

    The row order is preserved exactly. Splitting is deferred to
    ``split_arrays_by_manifest`` and uses the manifest ``split`` column only.
    """
    if manifest_df.empty:
        raise ValueError("Cannot load arrays from an empty manifest.")
    missing = _missing_columns(manifest_df.columns)
    if missing:
        raise ValueError(f"Manifest dataframe is missing required columns: {missing}")

    images = [
        load_image_from_path(path, target_size=target_size)
        for path in manifest_df["img_path"].astype(str)
    ]
    X = np.stack(images).astype(np.float32)
    y = manifest_df["label"].astype(int).to_numpy()
    metadata_df = manifest_df.reset_index(drop=True).copy()
    return X, y, metadata_df


def split_arrays_by_manifest(
    X: np.ndarray,
    y: np.ndarray,
    metadata_df: pd.DataFrame,
) -> dict[str, object]:
    """Split already-loaded arrays strictly by the manifest ``split`` column."""
    if len(X) != len(y) or len(X) != len(metadata_df):
        raise ValueError("X, y and metadata_df must have the same length.")
    if "split" not in metadata_df.columns:
        raise ValueError("metadata_df must contain a 'split' column.")

    result: dict[str, object] = {}
    for split in ALLOWED_SPLITS:
        mask = metadata_df["split"].astype(str).str.lower().to_numpy() == split
        result[f"X_{split}"] = X[mask]
        result[f"y_{split}"] = y[mask]
        result[f"metadata_{split}"] = metadata_df.loc[mask].reset_index(drop=True)
    return result


def _to_tensor_dataset(X: np.ndarray, y: np.ndarray):
    import torch
    from torch.utils.data import TensorDataset

    if X.ndim == 4 and X.shape[-1] == 3:
        X_tensor = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2)
    elif X.ndim == 3:
        X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    else:
        X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    return TensorDataset(X_tensor, y_tensor)


def _weighted_sampler(labels: np.ndarray):
    from torch.utils.data import WeightedRandomSampler

    counts = np.bincount(labels.astype(int), minlength=2)
    weights = np.zeros_like(counts, dtype=np.float64)
    nonzero = counts > 0
    weights[nonzero] = 1.0 / counts[nonzero]
    sample_weights = weights[labels.astype(int)]
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


def make_dataloaders_from_manifest(
    manifest_path: str | Path,
    target_size: int = 128,
    batch_size: int = 16,
    weighted_train_sampler: bool = False,
    num_workers: int = 0,
) -> tuple[dict[str, object], dict[str, object]]:
    """
    Build train/val/test dataloaders from a grouped manifest.

    Validation and test loaders are never shuffled. Train uses either shuffle or
    a weighted sampler, never both.
    """
    manifest_df = load_grouped_manifest(manifest_path)
    X, y, metadata = load_arrays_from_manifest(manifest_df, target_size=target_size)
    splits = split_arrays_by_manifest(X, y, metadata)
    from torch.utils.data import DataLoader

    loaders: dict[str, object] = {}
    split_metadata: dict[str, object] = {}
    for split in ALLOWED_SPLITS:
        X_split = splits[f"X_{split}"]
        y_split = splits[f"y_{split}"]
        dataset = _to_tensor_dataset(X_split, y_split)
        sampler = _weighted_sampler(y_split) if split == "train" and weighted_train_sampler else None
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train" and sampler is None),
            sampler=sampler,
            num_workers=num_workers,
        )
        split_metadata[split] = splits[f"metadata_{split}"]

    return loaders, split_metadata
