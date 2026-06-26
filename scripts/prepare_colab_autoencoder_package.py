"""Create a lightweight Colab patch package for the autoencoder phase.

The main ``qcnn_colab_package.zip`` already carries the principal grouped_split
ROI images. This patch adds only the new AE/downstream scripts, the grouped
manifest, the Mendeley ``auto_good`` CSV, documentation and optional auto-good
external images. The generated directory/zip stay outside git.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE_DIR = REPO_ROOT.parent / "qcnn_colab_autoencoder_patch"
DEFAULT_ZIP_PATH = REPO_ROOT.parent / "qcnn_colab_autoencoder_patch.zip"
PATCH_ROOT_NAME = "qcnn_colab_package"
DEFAULT_EXTERNAL_IMAGE_ROOT = REPO_ROOT.parent.parent / "Datos" / "malignant_lesions_foraug"
AUTO_GOOD_CSV = (
    REPO_ROOT
    / "docs"
    / "auditoria"
    / "diagnostics_external_segmentation_colab"
    / "external_qc_candidates_best_val"
    / "auto_good_segmentation_candidates.csv"
)

FILES_TO_INCLUDE = [
    "scripts/train_grouped_autoencoder.py",
    "scripts/analyze_autoencoder_densenet_downstream.py",
    "scripts/prepare_colab_autoencoder_package.py",
    "parteclasica/__init__.py",
    "parteclasica/grouped_manifest_loader.py",
    "parteclasica/grouped_splits.py",
    "data_splits/grouped_split_20260523_161200.csv",
    "docs/auditoria/28_protocolo_autoencoder_grouped_split.md",
    "docs/auditoria/18_notas_memoria_gradcam_instrucciones_futuras.md",
    "docs/auditoria/03_roadmap_proximos_pasos.md",
    "docs/auditoria/DECISION_LOG.md",
    "docs/auditoria/CHANGELOG_OPERATIVO.md",
    "docs/auditoria/diagnostics_external_segmentation_colab/external_qc_candidates_best_val/auto_good_segmentation_candidates.csv",
    "docs/auditoria/diagnostics_external_segmentation_colab/external_qc_candidates_best_val/manual_qc_review_table.csv",
    "docs/auditoria/diagnostics_external_segmentation_colab/external_qc_candidates_best_val/external_mendeley_manual_qc_table.csv",
]

COLAB_REQUIREMENTS = [
    "numpy",
    "pandas",
    "pillow",
    "opencv-python-headless",
    "scikit-learn",
    "torch",
    "torchvision",
    "matplotlib",
]

DEFAULT_DENSENET_PREDICTIONS = (
    "/content/drive/MyDrive/qcnn_colab/final_grouped_densenet_aug_analysis/"
    "20260601_grouped_densenet_aug_final_200e_analysis/diagnostics/"
    "predictions_all_runs_all_splits.csv"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    dst = package_dir / PATCH_ROOT_NAME / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    add_manifest_row(package_dir, manifest_rows, "repo_file", dst)


def read_auto_good_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"auto_good CSV not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def copy_auto_good_images(package_dir: Path, external_root: Path, manifest_rows: list[dict[str, str]]) -> int:
    rows = read_auto_good_rows(AUTO_GOOD_CSV)
    image_names = sorted({Path(str(row.get("image_path", ""))).name for row in rows if row.get("image_path")})
    if not external_root.exists():
        raise FileNotFoundError(f"External image root not found: {external_root}")
    copied = 0
    missing: list[str] = []
    dst_root = package_dir / PATCH_ROOT_NAME / "data" / "external_malignant_lesions_foraug"
    for name in image_names:
        src = external_root / name
        if not src.exists():
            missing.append(name)
            continue
        dst = dst_root / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        add_manifest_row(package_dir, manifest_rows, "external_auto_good_image", dst)
        copied += 1
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(f"{len(missing)} auto_good images missing under {external_root}. First: {preview}")
    return copied


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_requirements(package_dir: Path, manifest_rows: list[dict[str, str]]) -> None:
    path = package_dir / PATCH_ROOT_NAME / "requirements_colab_autoencoder.txt"
    path.write_text("\n".join(COLAB_REQUIREMENTS) + "\n", encoding="utf-8")
    add_manifest_row(package_dir, manifest_rows, "generated_file", path)


def write_runner(package_dir: Path, manifest_rows: list[dict[str, str]]) -> None:
    text = f"""#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="${{PACKAGE_ROOT:-/content/qcnn_colab_package}}"
DRIVE_ROOT="${{DRIVE_ROOT:-/content/drive/MyDrive/qcnn_colab}}"
AE_OUTPUT_ROOT="${{AE_OUTPUT_ROOT:-$DRIVE_ROOT/autoencoder_grouped}}"
DOWNSTREAM_OUTPUT_ROOT="${{DOWNSTREAM_OUTPUT_ROOT:-$DRIVE_ROOT/autoencoder_downstream}}"
EXTERNAL_IMAGE_ROOT="${{EXTERNAL_IMAGE_ROOT:-/content/qcnn_segmentation/qcnn_colab_external_segmentation_package/data/external_malignant_lesions_foraug}}"
DENSENET_PREDICTIONS_CSV="${{DENSENET_PREDICTIONS_CSV:-{DEFAULT_DENSENET_PREDICTIONS}}}"
PYTHON_BIN="${{PYTHON_BIN:-python}}"

cd "$PACKAGE_ROOT"
mkdir -p "$AE_OUTPUT_ROOT" "$DOWNSTREAM_OUTPUT_ROOT"

echo "[AE] Dry-run external input resolution"
$PYTHON_BIN scripts/train_grouped_autoencoder.py \
  --strategy ae_external_unsup \
  --external-image-root "$EXTERNAL_IMAGE_ROOT" \
  --dry-run \
  --tag colab_dry_run_external \
  --output-root "$AE_OUTPUT_ROOT"

echo "[AE] Training AE_base"
$PYTHON_BIN scripts/train_grouped_autoencoder.py \
  --strategy ae_base \
  --output-root "$AE_OUTPUT_ROOT" \
  --tag ae_base_128_latent128 \
  --epochs 120 \
  --patience 18 \
  --lr-patience 6 \
  --batch-size 32 \
  --image-size 128 \
  --latent-dim 128 \
  --learning-rate 1e-3 \
  --weight-decay 1e-4 \
  --num-workers 2 \
  --device auto \
  --amp \
  --allow-training

echo "[AE] Training AE_external_unsup"
$PYTHON_BIN scripts/train_grouped_autoencoder.py \
  --strategy ae_external_unsup \
  --external-image-root "$EXTERNAL_IMAGE_ROOT" \
  --external-crop-mode bbox_from_csv \
  --output-root "$AE_OUTPUT_ROOT" \
  --tag ae_external_unsup_128_latent128 \
  --epochs 120 \
  --patience 18 \
  --lr-patience 6 \
  --batch-size 32 \
  --image-size 128 \
  --latent-dim 128 \
  --learning-rate 1e-3 \
  --weight-decay 1e-4 \
  --num-workers 2 \
  --device auto \
  --amp \
  --allow-training

latest_run() {{
  local pattern="$1"
  find "$AE_OUTPUT_ROOT" -maxdepth 1 -type d -name "$pattern" -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-
}}

AE_BASE_RUN="$(latest_run '*ae_base_128_latent128*')"
AE_EXTERNAL_RUN="$(latest_run '*ae_external_unsup_128_latent128*')"

if [[ -z "$AE_BASE_RUN" || -z "$AE_EXTERNAL_RUN" ]]; then
  echo "Could not resolve AE run directories under $AE_OUTPUT_ROOT" >&2
  exit 1
fi

echo "[AE downstream] Dry-run input validation"
$PYTHON_BIN scripts/analyze_autoencoder_densenet_downstream.py \
  --ae-run "AE_base=$AE_BASE_RUN" \
  --ae-run "AE_external_unsup=$AE_EXTERNAL_RUN" \
  --densenet-predictions-csv "$DENSENET_PREDICTIONS_CSV" \
  --model offline_classic_aug \
  --model offline_minority_balance_aug \
  --output-root "$DOWNSTREAM_OUTPUT_ROOT" \
  --tag ae_densenet_val_only_dry_run \
  --dry-run

if [[ -f "$DENSENET_PREDICTIONS_CSV" ]]; then
  echo "[AE downstream] Validation-only analysis"
  $PYTHON_BIN scripts/analyze_autoencoder_densenet_downstream.py \
    --ae-run "AE_base=$AE_BASE_RUN" \
    --ae-run "AE_external_unsup=$AE_EXTERNAL_RUN" \
    --densenet-predictions-csv "$DENSENET_PREDICTIONS_CSV" \
    --model offline_classic_aug \
    --model offline_minority_balance_aug \
    --output-root "$DOWNSTREAM_OUTPUT_ROOT" \
    --tag ae_densenet_val_only
else
  echo "DenseNet predictions CSV not found; downstream validation-only analysis skipped: $DENSENET_PREDICTIONS_CSV"
fi
"""
    path = package_dir / PATCH_ROOT_NAME / "scripts" / "run_autoencoder_colab_phase.sh"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    add_manifest_row(package_dir, manifest_rows, "generated_file", path)


def write_readme(package_dir: Path, include_auto_good_images: bool, copied_external_images: int, manifest_rows: list[dict[str, str]]) -> None:
    external_root = (
        "/content/qcnn_colab_package/data/external_malignant_lesions_foraug"
        if include_auto_good_images
        else "/content/qcnn_segmentation/qcnn_colab_external_segmentation_package/data/external_malignant_lesions_foraug"
    )
    text = f"""# QCNN autoencoder Colab patch

This is a lightweight patch for the existing `qcnn_colab_package.zip`. It does
not duplicate the principal ROI dataset. Unzip it over `/content` after the main
package so the new files land under `/content/qcnn_colab_package`.

Default content:

- `scripts/train_grouped_autoencoder.py`
- `scripts/analyze_autoencoder_densenet_downstream.py`
- `scripts/run_autoencoder_colab_phase.sh`
- grouped split and lightweight loader files
- `auto_good_segmentation_candidates.csv` and QC tables

Included auto-good external images: {copied_external_images}

Recommended Colab setup:

```bash
cp /content/drive/MyDrive/qcnn_colab_package.zip /content/
unzip -q /content/qcnn_colab_package.zip -d /content/
cp /content/drive/MyDrive/qcnn_colab_autoencoder_patch.zip /content/
unzip -q /content/qcnn_colab_autoencoder_patch.zip -d /content/
cd /content/qcnn_colab_package
pip install -r requirements_colab_autoencoder.txt
```

If the external segmentation package is already in Drive, unpack it once per
runtime:

```bash
unzip -q /content/drive/MyDrive/qcnn_colab/qcnn_colab_external_segmentation_package.zip -d /content/qcnn_segmentation
```

Use this external image root unless auto-good images were bundled in the patch:

```text
{external_root}
```

Run the full validation-only phase, without touching test:

```bash
EXTERNAL_IMAGE_ROOT={external_root} bash scripts/run_autoencoder_colab_phase.sh
```

The downstream script uses only train/val unless you explicitly pass
`--allow-test`. Test should be enabled once only after the AE configuration,
feature set and downstream selection rule are frozen.
"""
    path = package_dir / PATCH_ROOT_NAME / "README_COLAB_AUTOENCODER_PATCH.md"
    path.write_text(text, encoding="utf-8")
    add_manifest_row(package_dir, manifest_rows, "generated_file", path)


def write_summary(package_dir: Path, include_auto_good_images: bool, copied_external_images: int, manifest_rows: list[dict[str, str]]) -> None:
    auto_good_rows = read_auto_good_rows(AUTO_GOOD_CSV)
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "patch_root_name": PATCH_ROOT_NAME,
        "auto_good_csv": str(AUTO_GOOD_CSV),
        "auto_good_rows": len(auto_good_rows),
        "include_auto_good_images": include_auto_good_images,
        "copied_external_images": copied_external_images,
        "selected_densenet_models": ["offline_classic_aug", "offline_minority_balance_aug"],
        "ae_strategies": ["ae_base", "ae_external_unsup"],
        "anti_leakage": {
            "external_mendeley": "CSV/bbox and optional images are used only as unlabeled train-only AE inputs.",
            "test": "AE and downstream scripts ignore test unless explicit final flags are passed.",
            "package": "Patch does not include checkpoints, zips, or training outputs.",
        },
    }
    path = package_dir / PATCH_ROOT_NAME / "PACKAGE_AUTOENCODER_SUMMARY.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    add_manifest_row(package_dir, manifest_rows, "generated_file", path)


def write_manifest(package_dir: Path, manifest_rows: list[dict[str, str]]) -> None:
    path = package_dir / PATCH_ROOT_NAME / "PACKAGE_AUTOENCODER_MANIFEST.csv"
    fieldnames = ["type", "relative_path", "size_bytes", "sha256"]
    write_csv(path, manifest_rows, fieldnames)


def zip_package(package_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package_dir.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(package_dir))


def prepare_package(package_dir: Path, zip_path: Path, overwrite: bool, include_auto_good_images: bool, external_image_root: Path) -> dict[str, object]:
    if package_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Package dir exists: {package_dir}. Use --overwrite.")
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)

    manifest_rows: list[dict[str, str]] = []
    for rel in FILES_TO_INCLUDE:
        copy_repo_file(rel, package_dir, manifest_rows)

    copied_external_images = 0
    if include_auto_good_images:
        copied_external_images = copy_auto_good_images(package_dir, external_image_root, manifest_rows)

    write_requirements(package_dir, manifest_rows)
    write_runner(package_dir, manifest_rows)
    write_readme(package_dir, include_auto_good_images, copied_external_images, manifest_rows)
    write_summary(package_dir, include_auto_good_images, copied_external_images, manifest_rows)
    write_manifest(package_dir, manifest_rows)
    zip_package(package_dir, zip_path)

    total_bytes = sum(path.stat().st_size for path in package_dir.rglob("*") if path.is_file())
    return {
        "package_dir": str(package_dir),
        "zip_path": str(zip_path),
        "package_size_mb": round(total_bytes / 1024 / 1024, 3),
        "zip_size_mb": round(zip_path.stat().st_size / 1024 / 1024, 3),
        "files": len([path for path in package_dir.rglob("*") if path.is_file()]),
        "include_auto_good_images": include_auto_good_images,
        "copied_external_images": copied_external_images,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE_DIR)
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--include-auto-good-images", action="store_true", help="Also copy the 90 auto_good original Mendeley images into the patch.")
    parser.add_argument("--external-image-root", type=Path, default=DEFAULT_EXTERNAL_IMAGE_ROOT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    package_dir = args.package_dir.expanduser().resolve()
    zip_path = args.zip_path.expanduser().resolve()
    external_image_root = args.external_image_root.expanduser().resolve()
    if package_dir == REPO_ROOT or REPO_ROOT in package_dir.parents:
        raise ValueError("Package directory must stay outside the git repository.")
    if zip_path == REPO_ROOT or REPO_ROOT in zip_path.parents:
        raise ValueError("Zip path must stay outside the git repository.")
    result = prepare_package(
        package_dir=package_dir,
        zip_path=zip_path,
        overwrite=args.overwrite,
        include_auto_good_images=args.include_auto_good_images,
        external_image_root=external_image_root,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
