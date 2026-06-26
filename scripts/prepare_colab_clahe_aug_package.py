"""Create the Colab package for grouped_split DenseNet CLAHE augmentation work.

The package is written outside this repository so ignored ROI images can travel
to Colab without being committed to git. It includes the CLAHE Optuna runner,
the final four-branch training suite, and the CLAHE-aware analysis script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE_DIR = REPO_ROOT.parent / "qcnn_colab_clahe_aug_package"
DEFAULT_ZIP_PATH = REPO_ROOT.parent / "qcnn_colab_clahe_aug_package.zip"
ROI_DIR = REPO_ROOT / "parteclasica" / "classicdata_RGB"
OFFICIAL_SPLIT = REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"

DOCS_TO_INCLUDE = [
    "docs/auditoria/22_plan_optuna_augmentacion_grouped_split.md",
    "docs/auditoria/23_colab_gpu_optuna_augmentacion.md",
    "docs/auditoria/25_colab_final_suite_densenet_aug.md",
    "docs/auditoria/24_resultados_optuna_augmentacion_grouped_split.md",
    "docs/auditoria/18_notas_memoria_gradcam_instrucciones_futuras.md",
    "docs/auditoria/DECISION_LOG.md",
    "docs/auditoria/CHANGELOG_OPERATIVO.md",
]

ROOT_FILES = [
    "README.md",
    "requirements.txt",
]

CODE_FILES = [
    "scripts/optuna_grouped_densenet_clahe_aug.py",
    "scripts/train_grouped_densenet_clahe_aug_final.py",
    "scripts/run_grouped_densenet_clahe_aug_final_suite.py",
    "scripts/analyze_grouped_densenet_clahe_aug_final_suite.py",
    "scripts/prepare_colab_clahe_aug_package.py",
    "scripts/diagnose_post_grouped_split.py",
    "scripts/bootstrap_augmented_densenet_test_metrics.py",
    "scripts/generate_augmented_mask_gradcam_overlays.py",
    "scripts/generate_mask_gradcam_audit.py",
    "scripts/generate_clahe_augmented_mask_gradcam_overlays.py",
    "scripts/train_grouped_densenet_candidates.py",
    "parteclasica/__init__.py",
    "parteclasica/models.py",
    "parteclasica/grouped_manifest_loader.py",
    "parteclasica/grouped_splits.py",
]

COLAB_REQUIREMENTS = [
    "numpy",
    "pandas",
    "pillow",
    "opencv-python-headless",
    "scikit-learn",
    "optuna",
    "torch",
    "torchvision",
    "tqdm",
    "matplotlib",
    "plotly",
    "umap-learn",
    "seaborn",
    "tensorboard",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file(src: Path, dst_root: Path, manifest_rows: list[dict[str, str]]) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Required file not found: {src}")
    rel = src.relative_to(REPO_ROOT)
    dst = dst_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    manifest_rows.append(
        {
            "type": "file",
            "relative_path": str(rel),
            "size_bytes": str(dst.stat().st_size),
            "sha256": _sha256(dst),
        }
    )


def _copy_tree_files(
    src_dir: Path,
    dst_root: Path,
    rel_root: Path,
    manifest_rows: list[dict[str, str]],
) -> None:
    if not src_dir.exists():
        raise FileNotFoundError(f"Required directory not found: {src_dir}")
    for src in sorted(src_dir.rglob("*")):
        if not src.is_file():
            continue
        if "__pycache__" in src.parts or src.suffix in {".pyc", ".pyo"}:
            continue
        rel = rel_root / src.relative_to(src_dir)
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest_rows.append(
            {
                "type": "roi_image" if rel_root == Path("parteclasica/classicdata_RGB") else "file",
                "relative_path": str(rel),
                "size_bytes": str(dst.stat().st_size),
                "sha256": _sha256(dst),
            }
        )


def _copy_roi_files_from_split(
    split_path: Path,
    src_dir: Path,
    dst_root: Path,
    manifest_rows: list[dict[str, str]],
) -> None:
    if not split_path.exists():
        raise FileNotFoundError(f"Official split not found: {split_path}")
    if not src_dir.exists():
        raise FileNotFoundError(f"ROI directory not found: {src_dir}")

    with split_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "filename" not in (reader.fieldnames or []):
            raise ValueError(f"Split manifest must contain a filename column: {split_path}")
        filenames = [row["filename"].strip() for row in reader if row.get("filename")]

    missing = []
    copied = set()
    rel_root = Path("parteclasica/classicdata_RGB")
    for filename in filenames:
        safe_name = Path(filename).name
        src = src_dir / safe_name
        if not src.exists():
            missing.append(filename)
            continue
        if safe_name in copied:
            continue
        copied.add(safe_name)
        rel = rel_root / safe_name
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest_rows.append(
            {
                "type": "roi_image",
                "relative_path": str(rel),
                "size_bytes": str(dst.stat().st_size),
                "sha256": _sha256(dst),
            }
        )

    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} ROI files referenced by the official split are missing. First: {preview}"
        )


def _write_colab_requirements(package_dir: Path, manifest_rows: list[dict[str, str]]) -> None:
    path = package_dir / "requirements_colab.txt"
    path.write_text("\n".join(COLAB_REQUIREMENTS) + "\n", encoding="utf-8")
    manifest_rows.append(
        {
            "type": "generated_file",
            "relative_path": "requirements_colab.txt",
            "size_bytes": str(path.stat().st_size),
            "sha256": _sha256(path),
        }
    )


def _write_package_readme(package_dir: Path, manifest_rows: list[dict[str, str]]) -> None:
    text = """# qcnn Colab package

Prepared for grouped_split DenseNet121 0blk CLAHE augmentation Optuna and final suite.

Input preprocessing contract: RGB contrast 1.5 -> replicate square padding -> Lanczos4 resize -> LAB-L CLAHE, matching the old `clahe_densenet0` benchmark pixel order.

Start in Colab from this directory after unzipping:

```bash
pip install -r requirements_colab.txt

# Phase 1: run one command per strategy; test pixels are not loaded by Optuna.
python scripts/optuna_grouped_densenet_clahe_aug.py --strategy no_aug --tag clahe_cv --trials 20 --epochs 50 --patience 8 --cv-folds 3
python scripts/optuna_grouped_densenet_clahe_aug.py --strategy online_aug --tag clahe_cv --trials 20 --epochs 50 --patience 8 --cv-folds 3
python scripts/optuna_grouped_densenet_clahe_aug.py --strategy offline_classic_aug --tag clahe_cv --trials 20 --epochs 50 --patience 8 --cv-folds 3
python scripts/optuna_grouped_densenet_clahe_aug.py --strategy offline_minority_balance_aug --tag clahe_cv --trials 20 --epochs 50 --patience 8 --cv-folds 3 --loss auto

# Phase 2: after Optuna outputs are complete, train the four final branches.
python scripts/run_grouped_densenet_clahe_aug_final_suite.py --params-root optuna_results/grouped_densenet_clahe_aug --epochs 200 --patience 25 --lr-patience 10

# Phase 3: point --suite-dir to the completed suite directory printed above.
python scripts/analyze_grouped_densenet_clahe_aug_final_suite.py --suite-dir results_grouped_densenet_clahe_aug_final/<suite_timestamp> --output-root results_grouped_densenet_clahe_aug_final

# Phase 3b: run paired bootstrap explicitly on the CLAHE final-suite zip.
python scripts/bootstrap_augmented_densenet_test_metrics.py --suite-zip <clahe_final_suite_zip> --output-dir docs/auditoria/diagnostics_clahe_aug_final/bootstrap --n-bootstrap 1000

# Phase 3c: run mask/Grad-CAM overlays after zipping final suite and analysis outputs.
python scripts/generate_clahe_augmented_mask_gradcam_overlays.py --suite-zip <clahe_final_suite_zip> --analysis-zip <clahe_analysis_zip> --segmentation-root <segmentacion_resultados_dir> --output-dir docs/auditoria/figures_clahe_aug_final/mask_gradcam --diagnostics-dir docs/auditoria/diagnostics_clahe_aug_final/mask_gradcam
```

Final-suite instructions are in:

`docs/auditoria/25_colab_final_suite_densenet_aug.md`

Optuna-runner background is in:

`docs/auditoria/23_colab_gpu_optuna_augmentacion.md`
"""
    path = package_dir / "README_COLAB_PACKAGE.md"
    path.write_text(text, encoding="utf-8")
    manifest_rows.append(
        {
            "type": "generated_file",
            "relative_path": "README_COLAB_PACKAGE.md",
            "size_bytes": str(path.stat().st_size),
            "sha256": _sha256(path),
        }
    )


def _write_manifest(package_dir: Path, rows: list[dict[str, str]]) -> None:
    path = package_dir / "PACKAGE_MANIFEST.csv"
    fieldnames = ["type", "relative_path", "size_bytes", "sha256"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _zip_package(package_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(package_dir.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=path.relative_to(package_dir.parent))


def prepare_package(package_dir: Path, zip_path: Path, overwrite: bool) -> tuple[Path, Path]:
    if package_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Package directory already exists: {package_dir}. Pass --overwrite.")
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)

    manifest_rows: list[dict[str, str]] = []
    for rel in ROOT_FILES + CODE_FILES + DOCS_TO_INCLUDE:
        _copy_file(REPO_ROOT / rel, package_dir, manifest_rows)
    _copy_file(OFFICIAL_SPLIT, package_dir, manifest_rows)
    _copy_roi_files_from_split(OFFICIAL_SPLIT, ROI_DIR, package_dir, manifest_rows)
    _write_colab_requirements(package_dir, manifest_rows)
    _write_package_readme(package_dir, manifest_rows)
    _write_manifest(package_dir, manifest_rows)
    _zip_package(package_dir, zip_path)
    return package_dir, zip_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", default=str(DEFAULT_PACKAGE_DIR))
    parser.add_argument("--zip-path", default=str(DEFAULT_ZIP_PATH))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    package_dir = Path(args.package_dir).expanduser().resolve()
    zip_path = Path(args.zip_path).expanduser().resolve()
    if package_dir == REPO_ROOT or REPO_ROOT in package_dir.parents:
        raise ValueError("Package directory must stay outside the git repository.")
    if zip_path == REPO_ROOT or REPO_ROOT in zip_path.parents:
        raise ValueError("Zip path must stay outside the git repository.")

    created_dir, created_zip = prepare_package(package_dir, zip_path, overwrite=args.overwrite)
    print(f"Created package directory: {created_dir}")
    print(f"Created zip: {created_zip}")
    print(f"Prepared at: {datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
