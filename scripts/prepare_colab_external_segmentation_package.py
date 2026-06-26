"""Create a portable Colab package for external lesion segmentation.

The package is written outside this repository. It includes the audited
principal original/mask pairs needed to train a segmenter and the external
Mendeley images as future inference/QC inputs. Raw data are copied only into the
external package directory/zip, never into the git repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE_DIR = REPO_ROOT.parent / "qcnn_colab_external_segmentation_package"
DEFAULT_ZIP_PATH = REPO_ROOT.parent / "qcnn_colab_external_segmentation_package.zip"
DEFAULT_SEGMENTATION_MANIFEST = (
    REPO_ROOT
    / "docs"
    / "auditoria"
    / "diagnostics_external_segmentation"
    / "external_segmentation_manifest.csv"
)

FILES_TO_INCLUDE = [
    "scripts/train_external_segmentation.py",
    "scripts/audit_external_segmentation_dataset.py",
    "scripts/visualize_external_segmentation_qc.py",
    "data_splits/grouped_split_20260523_161200.csv",
    "docs/auditoria/26_plan_segmentacion_dataset_externo.md",
    "docs/auditoria/diagnostics_external_segmentation/external_segmentation_summary.json",
    "docs/auditoria/18_notas_memoria_gradcam_instrucciones_futuras.md",
    "docs/auditoria/DECISION_LOG.md",
    "docs/auditoria/CHANGELOG_OPERATIVO.md",
]

COLAB_REQUIREMENTS = [
    "numpy",
    "pillow",
    "matplotlib",
    "torch",
    "torchvision",
    "tqdm",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(value: str, fallback: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    text = text.strip("._")
    return text or fallback


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Segmentation manifest not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def add_manifest_row(package_dir: Path, rows: list[dict[str, str]], artifact_type: str, path: Path) -> None:
    rows.append(
        {
            "type": artifact_type,
            "relative_path": str(path.relative_to(package_dir)),
            "size_bytes": str(path.stat().st_size),
            "sha256": sha256_file(path),
        }
    )


def copy_repo_file(rel: str, package_dir: Path, manifest_rows: list[dict[str, str]]) -> None:
    src = REPO_ROOT / rel
    if not src.exists():
        raise FileNotFoundError(f"Required repo file not found: {src}")
    dst = package_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    add_manifest_row(package_dir, manifest_rows, "repo_file", dst)


def portable_row(row: dict[str, str], package_dir: Path, row_idx: int, manifest_rows: list[dict[str, str]]) -> dict[str, str]:
    source = row.get("source_dataset", "")
    out = row.copy()

    if source == "principal_segmentation_resultados":
        case = safe_name(row.get("case_id", ""), f"case_{row_idx:04d}")
        case_root = package_dir / "data" / "principal_segmentation_resultados" / f"{row_idx:04d}_{case}"
        image_src = Path(row["image_path"])
        mask_src = Path(row["mask_path"])
        image_dst = case_root / "original.jpg"
        mask_dst = case_root / "mask.jpg"
        image_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_src, image_dst)
        shutil.copy2(mask_src, mask_dst)
        add_manifest_row(package_dir, manifest_rows, "principal_original", image_dst)
        add_manifest_row(package_dir, manifest_rows, "principal_mask", mask_dst)
        out["image_path"] = str(image_dst.relative_to(package_dir))
        out["mask_path"] = str(mask_dst.relative_to(package_dir))
        out["image_relpath"] = out["image_path"]
        out["mask_relpath"] = out["mask_path"]
        overlay = row.get("overlay_path", "")
        if overlay and Path(overlay).exists():
            overlay_dst = case_root / "overlay.jpg"
            shutil.copy2(Path(overlay), overlay_dst)
            add_manifest_row(package_dir, manifest_rows, "principal_overlay", overlay_dst)
            out["overlay_path"] = str(overlay_dst.relative_to(package_dir))
            out["overlay_exists"] = "True"

    elif source == "external_malignant_lesions_foraug":
        image_src = Path(row["image_path"])
        external_root = package_dir / "data" / "external_malignant_lesions_foraug"
        image_dst = external_root / image_src.name
        image_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_src, image_dst)
        add_manifest_row(package_dir, manifest_rows, "external_image", image_dst)
        out["image_path"] = str(image_dst.relative_to(package_dir))
        out["image_relpath"] = out["image_path"]

    return out


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_requirements(package_dir: Path, manifest_rows: list[dict[str, str]]) -> None:
    path = package_dir / "requirements_colab_segmentation.txt"
    path.write_text("\n".join(COLAB_REQUIREMENTS) + "\n", encoding="utf-8")
    add_manifest_row(package_dir, manifest_rows, "generated_file", path)


def write_readme(package_dir: Path, manifest_rows: list[dict[str, str]]) -> None:
    text = """# QCNN external segmentation Colab package

This package trains a lesion segmenter from the audited principal
`original.jpg`/`mask.jpg` pairs and keeps Mendeley images as external inference/QC
inputs. The external Mendeley label is malignant, not advanced.

Recommended Colab output directory:

`/content/drive/MyDrive/qcnn_colab/external_segmentation/<run_name>`

Run training from the unzipped package root:

```bash
python scripts/train_external_segmentation.py \\
  --manifest manifests/external_segmentation_manifest_colab.csv \\
  --output-dir /content/drive/MyDrive/qcnn_colab/external_segmentation/unet_256_run1 \\
  --epochs 60 \\
  --batch-size 8 \\
  --image-size 256 \\
  --learning-rate 0.001 \\
  --weight-decay 0.0001 \\
  --patience 10 \\
  --num-workers 2 \\
  --amp \\
  --augment-hflip \\
  --allow-training
```

The script saves `config.json`, `manifest_used_train_val.csv`, `history.csv`,
`checkpoint_best_val.pt`, `checkpoint_last.pt` and `metrics_basic.json` directly
in the output directory.
"""
    path = package_dir / "README_COLAB_SEGMENTATION.md"
    path.write_text(text, encoding="utf-8")
    add_manifest_row(package_dir, manifest_rows, "generated_file", path)


def write_package_manifest(package_dir: Path, manifest_rows: list[dict[str, str]]) -> None:
    path = package_dir / "PACKAGE_MANIFEST.csv"
    fieldnames = ["type", "relative_path", "size_bytes", "sha256"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)


def zip_package(package_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        root = package_dir.parent
        for path in sorted(package_dir.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(root))


def prepare_package(package_dir: Path, zip_path: Path, manifest_path: Path, overwrite: bool) -> dict[str, str]:
    if package_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Package dir exists: {package_dir}. Use --overwrite.")
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)

    package_manifest_rows: list[dict[str, str]] = []
    for rel in FILES_TO_INCLUDE:
        copy_repo_file(rel, package_dir, package_manifest_rows)

    source_rows = read_manifest(manifest_path)
    portable_rows = [
        portable_row(row, package_dir, idx, package_manifest_rows)
        for idx, row in enumerate(source_rows)
    ]
    portable_manifest = package_dir / "manifests" / "external_segmentation_manifest_colab.csv"
    write_csv(portable_manifest, portable_rows)
    add_manifest_row(package_dir, package_manifest_rows, "generated_manifest", portable_manifest)

    write_requirements(package_dir, package_manifest_rows)
    write_readme(package_dir, package_manifest_rows)

    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_manifest": str(manifest_path),
        "portable_manifest": str(portable_manifest.relative_to(package_dir)),
        "principal_rows": sum(row.get("source_dataset") == "principal_segmentation_resultados" for row in source_rows),
        "external_rows": sum(row.get("source_dataset") == "external_malignant_lesions_foraug" for row in source_rows),
        "anti_leakage": "Package preserves grouped_split labels; test is not used for training/selection.",
    }
    summary_path = package_dir / "PACKAGE_SUMMARY.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    add_manifest_row(package_dir, package_manifest_rows, "generated_file", summary_path)

    write_package_manifest(package_dir, package_manifest_rows)
    zip_package(package_dir, zip_path)
    return {"package_dir": str(package_dir), "zip_path": str(zip_path), **summary}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE_DIR)
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SEGMENTATION_MANIFEST)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = prepare_package(args.package_dir, args.zip_path, args.manifest, args.overwrite)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
