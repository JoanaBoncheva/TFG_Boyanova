from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from parteclasica.grouped_manifest_loader import (
    load_arrays_from_manifest,
    load_grouped_manifest,
    load_image_from_path,
    split_arrays_by_manifest,
)


def write_image(path: Path, color=(120, 40, 200)):
    Image.new("RGB", (18, 12), color=color).save(path)


def valid_manifest(tmp_path: Path):
    rows = []
    for split, group_id, label in [
        ("train", "100", 0),
        ("train", "101", 1),
        ("val", "102", 0),
        ("test", "103", 1),
    ]:
        img_path = tmp_path / f"{group_id}.jpg"
        write_image(img_path)
        rows.append(
            {
                "row_idx": len(rows),
                "ref": f"{group_id}-example",
                "filename": img_path.name,
                "img_path": str(img_path),
                "stage": label + 1,
                "label": label,
                "group_id": group_id,
                "split": split,
            }
        )
    path = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_grouped_manifest_requires_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"img_path": []}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_grouped_manifest(path)


def test_load_grouped_manifest_errors_if_image_missing(tmp_path):
    path = tmp_path / "missing_image.csv"
    pd.DataFrame(
        [
            {
                "img_path": str(tmp_path / "missing.jpg"),
                "label": 0,
                "stage": 1,
                "group_id": "100",
                "split": "train",
            }
        ]
    ).to_csv(path, index=False)

    with pytest.raises(FileNotFoundError):
        load_grouped_manifest(path)


def test_split_arrays_by_manifest_uses_split_column(tmp_path):
    manifest_path = valid_manifest(tmp_path)
    df = load_grouped_manifest(manifest_path)
    X = np.zeros((len(df), 4, 4, 3), dtype=np.float32)
    y = df["label"].to_numpy()

    splits = split_arrays_by_manifest(X, y, df)

    assert splits["X_train"].shape[0] == 2
    assert splits["X_val"].shape[0] == 1
    assert splits["X_test"].shape[0] == 1
    assert splits["metadata_test"].iloc[0]["group_id"] == "103"


def test_load_grouped_manifest_detects_group_leakage(tmp_path):
    manifest_path = valid_manifest(tmp_path)
    df = pd.read_csv(manifest_path)
    df["group_id"] = df["group_id"].astype(str)
    df.loc[df["split"] == "test", "group_id"] = "100"
    df.to_csv(manifest_path, index=False)

    with pytest.raises(ValueError, match="group leakage"):
        load_grouped_manifest(manifest_path)


def test_load_minimal_synthetic_image(tmp_path):
    img_path = tmp_path / "one.jpg"
    write_image(img_path)

    arr = load_image_from_path(img_path, target_size=16)

    assert arr.shape == (16, 16, 3)
    assert arr.dtype == np.float32
    assert 0.0 <= float(arr.min()) <= float(arr.max()) <= 1.0


def test_load_arrays_from_manifest_preserves_order(tmp_path):
    manifest_path = valid_manifest(tmp_path)
    df = load_grouped_manifest(manifest_path)

    X, y, metadata = load_arrays_from_manifest(df, target_size=16)

    assert X.shape == (4, 16, 16, 3)
    assert y.tolist() == df["label"].tolist()
    assert metadata["ref"].tolist() == df["ref"].tolist()
