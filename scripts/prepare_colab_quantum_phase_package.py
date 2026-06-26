"""Create a lightweight Colab package for the quantum phase.

The package contains code and documentation by default. Data roots are optional
because quantum/RGB pickle folders can be large and may be uploaded separately to
Drive. When ``--include-data`` is passed, only explicitly provided roots are
included.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = REPO_ROOT / "qcnn_colab_quantum_phase_package.zip"

CODE_PATHS = [
    "scripts/preprocess_grouped_quantum_closed.py",
    "scripts/train_grouped_quantum_cnn.py",
    "scripts/train_grouped_quantum_densenet3.py",
    "scripts/train_grouped_quantum_densenet_channels.py",
    "scripts/optuna_grouped_quantum_densenet_channels.py",
    "scripts/analyze_grouped_quantum_densenet_channels.py",
    "scripts/export_grouped_rgb_pkl.py",
    "scripts/train_grouped_classic_baseline_cnn.py",
    "parteclasica/grouped_manifest_loader.py",
    "parteclasica/grouped_splits.py",
    "parteclasica/models.py",
    "parteclasica/utils.py",
    "data_splits/grouped_split_20260523_161200.csv",
    "docs/auditoria/31_plan_fase_cuantica_grouped_split.md",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--include-data", action="store_true")
    parser.add_argument(
        "--data-root",
        action="append",
        type=Path,
        default=[],
        help="Optional data directory to include, e.g. cuantica/quantum_closed_grouped_128_str2_RUN.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def iter_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path


def write_readme(package_root: Path) -> Path:
    readme = package_root / "COLAB_QUANTUM_PHASE_README.md"
    readme.write_text(
        """# QCNN Colab quantum phase

Recommended order in a fresh GPU runtime for the revised DenseNet quantum-channel protocol:

1. Upload/unzip this package.
2. Upload and unzip the final quantum pkl data:

```bash
unzip -q qcnn_quantum_closed128_str2_numpy_final_20260604.zip -d .
```

This creates `cuantica/quantum_closed_grouped_128_str2_closed128_str2_numpy_final_20260604`.

3. Install project dependencies if needed: `pip install optuna pennylane scikit-learn seaborn tensorboard`.

Protocol update, 2026-06-11:

- The main quantum route is now DenseNet121 on selected quantum channels, not a
  small baseline CNN sweep.
- DenseNet `features.conv0` is replaced to accept the selected channel count
  directly. For the main top-k=4 route, `conv0.in_channels=4`.
- The replacement `conv0` is reinitialized and trainable by default because
  quantum channels are not RGB; the rest of the ImageNet backbone remains frozen
  unless `--unfreeze-blocks` is changed.
- Optuna uses GroupKFold K=3 over the official train+val pool by `group_id`; the
  official test split is excluded from the CV pool and is not loaded.
- Ranking is validation-only: `val_f1 -> val_mcc -> val_pr_auc`; the final
  trainer uses `val_f1 -> val_mcc -> val_pr_auc -> val_roc_auc -> -val_loss`.
- Loss is explicit. For maximum comparability with the classical DenseNet
  branches, the recommended main run uses focal loss. `--loss auto` remains
  available as an exploratory sensitivity analysis comparing focal and cross
  entropy.
- Post-hoc TensorBoard, figures, embeddings/SVM, Grad-CAM and bootstrap are
  reporting-only and must not reopen model, channel, checkpoint, threshold or
  loss selection.

4. Run Optuna for the main DenseNet fixed top-4 route after confirming the elbow
   plot selected channels `[11,5,8,2]`:

```bash
python scripts/optuna_grouped_quantum_densenet_channels.py \\
  --quantum-root cuantica/quantum_closed_grouped_128_str2_closed128_str2_numpy_final_20260604 \\
  --output-root optuna_results/grouped_quantum_densenet_channels \\
  --tag topk4_cv_valf1 \\
  --trials 20 \\
  --epochs 50 \\
  --patience 8 \\
  --cv-folds 3 \\
  --channel-mode list \\
  --channels 11,5,8,2 \\
  --loss focal \\
  --device cuda \\
  --num-workers 2 \\
  --no-pruner
```

5. Check the selected params:

```bash
find optuna_results/grouped_quantum_densenet_channels -name best_params.json | sort
```

6. Train the final fixed top-4 DenseNet. Add `--eval-test-final` only when the
   protocol is frozen and this is the single final test evaluation:

```bash
BEST_PARAMS="$(find optuna_results/grouped_quantum_densenet_channels -name best_params.json | sort | tail -n 1)"

python scripts/train_grouped_quantum_densenet_channels.py \\
  --quantum-root cuantica/quantum_closed_grouped_128_str2_closed128_str2_numpy_final_20260604 \\
  --params-json "$BEST_PARAMS" \\
  --output-root results_grouped_quantum_densenet_channels \\
  --model-key quantum_densenet_topk4_optuna_valf1 \\
  --tag final_topk4_valf1 \\
  --epochs 200 \\
  --patience 25 \\
  --lr-patience 10 \\
  --min-lr 1e-7 \\
  --seed 42 \\
  --device cuda \\
  --num-workers 2 \\
  --histogram-every 1 \\
  --activation-histogram-batches 1 \\
  --allow-training \\
  --eval-test-final
```

This final runner writes TensorBoard scalars/histograms, `history.csv`, confusion
matrices, ROC/PR curves, probability histograms, predictions and metrics. If you
are still exploring, remove `--eval-test-final` and do not run bootstrap/SVM test
analysis yet.

7. Run post-hoc analysis after the frozen final run:

```bash
RUN_DIR="$(dirname "$(find results_grouped_quantum_densenet_channels -name checkpoint_best_val.pt | sort | tail -n 1)")"

python scripts/analyze_grouped_quantum_densenet_channels.py \\
  --run-dir "$RUN_DIR" \\
  --quantum-root cuantica/quantum_closed_grouped_128_str2_closed128_str2_numpy_final_20260604 \\
  --output-dir results_grouped_quantum_densenet_channels/analysis_topk4_valf1 \\
  --batch-size 32 \\
  --device cuda \\
  --allow-test-analysis \\
  --n-bootstrap 1000
```

Grad-CAM in this analysis is exploratory: it overlays denseblock4 Grad-CAM on the
mean selected quantum-channel map and is not a model-selection criterion.

8. Optional if time allows: all-12-channel ablation with the same protocol.

```bash
python scripts/optuna_grouped_quantum_densenet_channels.py \\
  --quantum-root cuantica/quantum_closed_grouped_128_str2_closed128_str2_numpy_final_20260604 \\
  --output-root optuna_results/grouped_quantum_densenet_channels \\
  --tag all12_cv_valf1 \\
  --trials 20 \\
  --epochs 50 \\
  --patience 8 \\
  --cv-folds 3 \\
  --channel-mode all \\
  --loss auto \\
  --device cuda \\
  --num-workers 2 \\
  --no-pruner
```

The older Q-CNN full12/topk4 runners and the pseudo-RGB DenseNet3 runner remain
available only as diagnostics/ablations. They are no longer the main recommended
quantum path for the TFG narrative.

Augmentation note: do not apply arbitrary image augmentation directly to quantum
`.pkl` maps. Start without augmentation. Post-circuit flips require spatial flips
plus validated channel permutations and should be reported only as an ablation.
""",
        encoding="utf-8",
    )
    return readme


def add_path(zf: zipfile.ZipFile, path: Path, arc_root: Path = REPO_ROOT) -> int:
    count = 0
    for file_path in iter_files(path):
        zf.write(file_path, file_path.relative_to(arc_root))
        count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.zip_path.exists() and not args.overwrite:
        raise SystemExit(f"{args.zip_path} already exists; use --overwrite.")
    tmp_readme = write_readme(REPO_ROOT)
    manifest: list[dict[str, str | int]] = []
    try:
        with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel in CODE_PATHS:
                path = REPO_ROOT / rel
                if not path.exists():
                    manifest.append({"path": rel, "status": "missing", "files": 0})
                    continue
                files = add_path(zf, path)
                manifest.append({"path": rel, "status": "included", "files": files})
            add_path(zf, tmp_readme)
            manifest.append({"path": tmp_readme.name, "status": "included", "files": 1})

            if args.include_data:
                for root in args.data_root:
                    path = root if root.is_absolute() else REPO_ROOT / root
                    if not path.exists():
                        manifest.append({"path": str(root), "status": "missing", "files": 0})
                        continue
                    files = add_path(zf, path)
                    manifest.append({"path": str(root), "status": "included_data", "files": files})

            zf.writestr("package_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    finally:
        tmp_readme.unlink(missing_ok=True)

    print(f"Wrote {args.zip_path}")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
