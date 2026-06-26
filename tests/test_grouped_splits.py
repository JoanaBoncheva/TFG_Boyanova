from pathlib import Path

import pandas as pd
import pytest

from parteclasica.grouped_splits import (
    assign_split_column,
    extract_group_id,
    make_grouped_holdout_split,
    save_split_manifest,
    validate_group_split,
)


def synthetic_metadata(n_groups=24, images_per_group=2):
    rows = []
    for group_idx in range(n_groups):
        label = group_idx % 2
        for image_idx in range(images_per_group):
            rows.append(
                {
                    "row_idx": len(rows),
                    "ref": f"{10000 + group_idx}-010101-300481-{image_idx:02d}.jpg",
                    "filename": f"{10000 + group_idx}-010101-300481-{image_idx:02d}.jpg",
                    "img_path": f"/tmp/{10000 + group_idx}-{image_idx}.jpg",
                    "stage": label + 1,
                    "label": label,
                    "group_id": str(10000 + group_idx),
                    "matched": True,
                }
            )
    return pd.DataFrame(rows)


def test_extract_group_id_handles_project_references():
    assert extract_group_id("30745-010408-300481-01") == "30745"
    assert extract_group_id("19909-z2023-300481-12042023-1.JPG") == "19909"
    assert extract_group_id("  57644_300481_6-6-2018_DSC_0855.jpg ") == "57644"
    assert extract_group_id("sin-prefijo_extra.jpg") == "sin"


def test_make_grouped_holdout_split_has_no_group_overlap():
    df = synthetic_metadata()
    train_idx, val_idx, test_idx = make_grouped_holdout_split(
        df,
        test_size=0.2,
        val_size=0.2,
        seed=7,
        n_candidates=100,
    )
    split_df = assign_split_column(df, train_idx, val_idx, test_idx)
    result = validate_group_split(split_df, "split")

    assert result["has_group_leakage"] is False
    assert len(result["crossed_groups"]) == 0
    assert result["split_counts"]["train"] + result["split_counts"]["val"] + result["split_counts"]["test"] == len(df)


def test_validate_group_split_detects_forced_leakage():
    df = synthetic_metadata(n_groups=4, images_per_group=2)
    df["split"] = "train"
    same_group_rows = df.index[df["group_id"] == df.loc[0, "group_id"]].tolist()
    df.loc[same_group_rows[0], "split"] = "train"
    df.loc[same_group_rows[1], "split"] = "test"

    result = validate_group_split(df, "split")

    assert result["has_group_leakage"] is True
    assert len(result["crossed_groups"]) == 1
    assert result["crossed_groups"][0]["group_id"] == df.loc[0, "group_id"]


def test_save_split_manifest_does_not_overwrite(tmp_path):
    df = synthetic_metadata(n_groups=3, images_per_group=1)
    df["split"] = ["train", "val", "test"]
    output = tmp_path / "manifest.csv"

    save_split_manifest(df, output)

    assert output.exists()
    with pytest.raises(FileExistsError):
        save_split_manifest(df, output)
