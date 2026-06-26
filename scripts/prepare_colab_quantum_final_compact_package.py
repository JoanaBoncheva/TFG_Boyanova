"""Create the Colab package for the compact final quantum phase.

Package focus:
- DenseNet121 quantum MI-top4 ablation (`channels=2,5,10,11`).
- QAE_base/full12 and monoclase QAE over the principal quantum maps only.
- Downstream classical classifiers over QAE embeddings/reconstruction errors.

No Mendeley/external data are included or used in this package.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = REPO_ROOT / "qcnn_colab_quantum_final_compact_package.zip"

CODE_PATHS = [
    "scripts/preprocess_grouped_quantum_closed.py",
    "scripts/train_grouped_quantum_densenet_channels.py",
    "scripts/optuna_grouped_quantum_densenet_channels.py",
    "scripts/analyze_grouped_quantum_densenet_channels.py",
    "scripts/train_grouped_quantum_autoencoder.py",
    "scripts/analyze_quantum_autoencoder_downstream.py",
    "scripts/analyze_quantum_channel_mutual_information.py",
    "parteclasica/grouped_manifest_loader.py",
    "parteclasica/grouped_splits.py",
    "parteclasica/models.py",
    "parteclasica/utils.py",
    "data_splits/grouped_split_20260523_161200.csv",
    "docs/resultados/31_plan_fase_cuantica_grouped_split.md",
    "docs/resultados/34_resultados_quantum_densenet_topk4_grouped_split.md",
    "docs/resultados/35_plan_quantum_final_compact_mitop4_qae.md",
    "docs/resultados/37_plan_ablation_quantum_mcc_alpha.md",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--include-data", action="store_true")
    parser.add_argument("--data-root", action="append", type=Path, default=[])
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def iter_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path


def write_requirements(package_root: Path) -> Path:
    path = package_root / "requirements_colab_quantum_final.txt"
    path.write_text(
        "\n".join([
            "optuna",
            "scikit-learn",
            "seaborn",
            "tensorboard",
            "umap-learn",
            "matplotlib",
            "pandas",
            "numpy",
        ]) + "\n",
        encoding="utf-8",
    )
    return path


def write_readme(package_root: Path) -> Path:
    path = package_root / "README_COLAB_QUANTUM_FINAL_COMPACT.md"
    path.write_text(r"""# Colab quantum final compact phase

This package runs the compact final quantum phase without Mendeley/external data:

1. DenseNet121 MI-top4 MCC-first ablation with channels `[2,5,10,11]` and focal alpha `[0.3,0.6]`.
2. QAE_base full12 on the principal quantum maps.
3. QAE class0/class1 monoclase ablations.
4. Downstream classical classifiers over QAE embeddings and reconstruction errors.

All heavy outputs must be written directly to real Drive.

## 0. Mount Drive and unzip package/data

```python
from google.colab import drive
from pathlib import Path

drive.mount("/content/drive")
assert Path("/content/drive/MyDrive").is_dir()
```

```bash
%%bash
set -euo pipefail

PACKAGE_ZIP="/content/drive/MyDrive/qcnn_colab_quantum_final_compact_package.zip"
QUANTUM_ZIP="/content/drive/MyDrive/qcnn_quantum_closed128_str2_numpy_final_20260604.zip"

test -f "$PACKAGE_ZIP"
test -f "$QUANTUM_ZIP"

rm -rf /content/qcnn_quantum_final_work
mkdir -p /content/qcnn_quantum_final_work
cd /content/qcnn_quantum_final_work
unzip -oq "$PACKAGE_ZIP" -d /content/qcnn_quantum_final_work
unzip -oq "$QUANTUM_ZIP" -d /content/qcnn_quantum_final_work
python -m pip install -q -r requirements_colab_quantum_final.txt
find /content/qcnn_quantum_final_work -name quantum_manifest.csv -print
```

## 1. Environment in real Drive

```bash
%%bash
set -euo pipefail
cd /content/qcnn_quantum_final_work

RUN_ID="$(date +%Y%m%d_%H%M%S)_quantum_final_mitop4_qae"
OUT_ROOT="/content/drive/MyDrive/qcnn_quantum_final_${RUN_ID}"

cat > quantum_final_env.sh <<EOF
export RUN_ID="$RUN_ID"
export OUT_ROOT="$OUT_ROOT"
export QUANTUM_ROOT="/content/qcnn_quantum_final_work/quantum_closed_grouped_128_str2_closed128_str2_numpy_final_20260604"
export OPTUNA_ROOT="$OUT_ROOT/optuna_results"
export FINAL_ROOT="$OUT_ROOT/results"
export ANALYSIS_ROOT="$OUT_ROOT/analysis"
export QAE_ROOT="$OUT_ROOT/qae"
export DOWNSTREAM_ROOT="$OUT_ROOT/downstream"
export LOG_ROOT="$OUT_ROOT/logs"
export TB_ROOT="$OUT_ROOT/tensorboard"
export DOCS_OUT="$OUT_ROOT/docs/resultados"
EOF

source quantum_final_env.sh
mkdir -p "$OUT_ROOT" "$OPTUNA_ROOT" "$FINAL_ROOT" "$ANALYSIS_ROOT" "$QAE_ROOT" "$DOWNSTREAM_ROOT" "$LOG_ROOT" "$TB_ROOT" "$DOCS_OUT"
echo "drive write test" > "$OUT_ROOT/drive_write_test.txt"
test -s "$OUT_ROOT/drive_write_test.txt"
cp quantum_final_env.sh "$OUT_ROOT/quantum_final_env.sh"
cat quantum_final_env.sh
sync
```

## 2. Fix quantum manifest paths after unzip

```bash
%%bash
set -euo pipefail
cd /content/qcnn_quantum_final_work
source quantum_final_env.sh

python - <<'PY'
from pathlib import Path
import pandas as pd
import os

root = Path(os.environ["QUANTUM_ROOT"])
manifest = root / "quantum_manifest.csv"
df = pd.read_csv(manifest)

def resolve(row):
    p = Path(str(row["quantum_path"]))
    if p.exists():
        return str(p)
    candidate = root / str(row["split"]).lower() / p.name
    return str(candidate)

df["quantum_path"] = df.apply(resolve, axis=1)
missing = df["quantum_path"].map(lambda p: not Path(p).exists())
print("manifest:", manifest)
print("missing:", int(missing.sum()))
assert not missing.any()
df.to_csv(manifest, index=False)
PY
sync
```

## 3. Optuna DenseNet MI-top4 MCC-first alpha 0.3-0.6

```bash
%%bash
set -euo pipefail
cd /content/qcnn_quantum_final_work
source quantum_final_env.sh
mkdir -p "$OPTUNA_ROOT" "$LOG_ROOT"

python scripts/optuna_grouped_quantum_densenet_channels.py \
  --quantum-root "$QUANTUM_ROOT" \
  --output-root "$OPTUNA_ROOT" \
  --tag mitop4_mcc_alpha03_06 \
  --trials 20 \
  --epochs 50 \
  --patience 8 \
  --cv-folds 3 \
  --channel-mode list \
  --channels 2,5,10,11 \
  --loss focal \
  --normalization train_standardize \
  --weights imagenet \
  --unfreeze-blocks 0 \
  --train-conv0 \
  --reinit-conv0 \
  --device cuda \
  --seed 42 \
  --num-workers 2 \
  --no-pruner \
  2>&1 | tee "$LOG_ROOT/optuna_mitop4_mcc_alpha03_06.log"

find "$OPTUNA_ROOT" -name best_params.json | sort | tee "$LOG_ROOT/optuna_best_params_files.txt"
test "$(find "$OPTUNA_ROOT" -name best_params.json | wc -l)" -ge 1
cat > "$OUT_ROOT/PHASE_OPTUNA_MCC_ALPHA_DONE.txt" <<EOF
RUN_ID=$RUN_ID
FINISHED_AT=$(date -Iseconds)
BEST_PARAMS=$(find "$OPTUNA_ROOT" -name best_params.json | sort | tail -n 1)
EOF
sync
```

## 4. Final DenseNet MI-top4 MCC-first

```bash
%%bash
set -euo pipefail
cd /content/qcnn_quantum_final_work
source quantum_final_env.sh
mkdir -p "$FINAL_ROOT" "$LOG_ROOT" "$TB_ROOT"

BEST_PARAMS="$(find "$OPTUNA_ROOT" -name best_params.json | sort | tail -n 1)"
test -f "$BEST_PARAMS"

python scripts/train_grouped_quantum_densenet_channels.py \
  --quantum-root "$QUANTUM_ROOT" \
  --params-json "$BEST_PARAMS" \
  --output-root "$FINAL_ROOT" \
  --model-key quantum_densenet_mitop4_mcc_alpha03_06 \
  --tag final_mitop4_mcc_alpha03_06 \
  --epochs 200 \
  --patience 25 \
  --lr-patience 10 \
  --min-lr 1e-7 \
  --selection-mode val_mcc_rank \
  --device cuda \
  --seed 42 \
  --num-workers 2 \
  --tensorboard-log "$TB_ROOT/final_mitop4_mcc_alpha03_06" \
  --histogram-every 1 \
  --activation-histogram-batches 1 \
  --allow-training \
  --eval-test-final \
  2>&1 | tee "$LOG_ROOT/final_mitop4_mcc_alpha03_06.log"

RUN_DIR="$(find "$FINAL_ROOT" -maxdepth 1 -type d -name '*quantum_densenet_mitop4_mcc_alpha03_06*' | sort | tail -n 1)"
test -d "$RUN_DIR"
for f in config.json selected_channels.json channel_stats_train.csv history.csv checkpoint_best_val.pt model_state.pt metrics_train_val_test.csv predictions_all_splits.csv run_summary.json manifest_outputs.csv; do
  test -s "$RUN_DIR/$f" || { echo "Missing $RUN_DIR/$f"; exit 1; }
done
find "$RUN_DIR" -type f | sort > "$RUN_DIR/artifact_index.txt"
cat > "$OUT_ROOT/PHASE_FINAL_DENSENET_MCC_ALPHA_DONE.txt" <<EOF
RUN_ID=$RUN_ID
RUN_DIR=$RUN_DIR
FINISHED_AT=$(date -Iseconds)
EOF
sync
```

## 5. Post-hoc DenseNet MI-top4 MCC-first

```bash
%%bash
set -euo pipefail
cd /content/qcnn_quantum_final_work
source quantum_final_env.sh
mkdir -p "$ANALYSIS_ROOT" "$LOG_ROOT"

RUN_DIR="$(find "$FINAL_ROOT" -maxdepth 1 -type d -name '*quantum_densenet_mitop4_mcc_alpha03_06*' | sort | tail -n 1)"
ANALYSIS_DIR="$ANALYSIS_ROOT/mitop4_mcc_alpha03_06_posthoc"

python scripts/analyze_grouped_quantum_densenet_channels.py \
  --run-dir "$RUN_DIR" \
  --quantum-root "$QUANTUM_ROOT" \
  --output-dir "$ANALYSIS_DIR" \
  --batch-size 32 \
  --device cuda \
  --allow-test-analysis \
  --n-bootstrap 1000 \
  2>&1 | tee "$LOG_ROOT/posthoc_mitop4_mcc_alpha03_06.log"

test -s "$ANALYSIS_DIR/analysis_summary.json"
find "$ANALYSIS_DIR" -type f | sort > "$ANALYSIS_DIR/artifact_index.txt"
cat > "$OUT_ROOT/PHASE_ANALYSIS_DENSENET_MCC_ALPHA_DONE.txt" <<EOF
RUN_ID=$RUN_ID
ANALYSIS_DIR=$ANALYSIS_DIR
FINISHED_AT=$(date -Iseconds)
EOF
sync
```

## 6. QAE_base full12

```bash
%%bash
set -euo pipefail
cd /content/qcnn_quantum_final_work
source quantum_final_env.sh
mkdir -p "$QAE_ROOT" "$LOG_ROOT" "$TB_ROOT"

python scripts/train_grouped_quantum_autoencoder.py \
  --quantum-root "$QUANTUM_ROOT" \
  --output-root "$QAE_ROOT" \
  --model-key qae_base_full12 \
  --tag base_full12_val_loss \
  --train-class all \
  --channel-mode all \
  --normalization train_standardize \
  --latent-dim 128 \
  --dropout 0.1 \
  --epochs 120 \
  --batch-size 32 \
  --learning-rate 1e-4 \
  --weight-decay 1e-5 \
  --patience 20 \
  --lr-patience 7 \
  --device cuda \
  --seed 42 \
  --num-workers 2 \
  --tensorboard-log "$TB_ROOT/qae_base_full12" \
  --allow-training \
  --eval-test-final \
  2>&1 | tee "$LOG_ROOT/qae_base_full12.log"

QAE_BASE="$(find "$QAE_ROOT" -maxdepth 1 -type d -name '*qae_base_full12*' | sort | tail -n 1)"
test -d "$QAE_BASE"
for f in config.json history.csv checkpoint_best_val.pt checkpoint_last.pt reconstruction_metrics_train_val_test.csv reconstruction_errors_all_splits.csv embeddings_train.npz embeddings_val.npz embeddings_test.npz manifest_outputs.csv; do
  test -s "$QAE_BASE/$f" || { echo "Missing $QAE_BASE/$f"; exit 1; }
done
find "$QAE_BASE" -type f | sort > "$QAE_BASE/artifact_index.txt"
sync
```

## 7. QAE monoclase class0/class1

```bash
%%bash
set -euo pipefail
cd /content/qcnn_quantum_final_work
source quantum_final_env.sh
mkdir -p "$QAE_ROOT" "$LOG_ROOT" "$TB_ROOT"

for CLASS in 0 1; do
  python scripts/train_grouped_quantum_autoencoder.py \
    --quantum-root "$QUANTUM_ROOT" \
    --output-root "$QAE_ROOT" \
    --model-key "qae_class${CLASS}_full12" \
    --tag "class${CLASS}_full12_val_loss" \
    --train-class "$CLASS" \
    --channel-mode all \
    --normalization train_standardize \
    --latent-dim 128 \
    --dropout 0.1 \
    --epochs 120 \
    --batch-size 32 \
    --learning-rate 1e-4 \
    --weight-decay 1e-5 \
    --patience 20 \
    --lr-patience 7 \
    --device cuda \
    --seed 42 \
    --num-workers 2 \
    --tensorboard-log "$TB_ROOT/qae_class${CLASS}_full12" \
    --allow-training \
    --eval-test-final \
    2>&1 | tee "$LOG_ROOT/qae_class${CLASS}_full12.log"
done

find "$QAE_ROOT" -maxdepth 1 -type d -name '*qae_class*_full12*' | sort | tee "$LOG_ROOT/qae_class_runs.txt"
test "$(find "$QAE_ROOT" -maxdepth 1 -type d -name '*qae_class*_full12*' | wc -l)" -ge 2
sync
```

## 8. QAE downstream classifiers

```bash
%%bash
set -euo pipefail
cd /content/qcnn_quantum_final_work
source quantum_final_env.sh
mkdir -p "$DOWNSTREAM_ROOT" "$LOG_ROOT"

QAE_BASE="$(find "$QAE_ROOT" -maxdepth 1 -type d -name '*qae_base_full12*' | sort | tail -n 1)"
QAE_C0="$(find "$QAE_ROOT" -maxdepth 1 -type d -name '*qae_class0_full12*' | sort | tail -n 1)"
QAE_C1="$(find "$QAE_ROOT" -maxdepth 1 -type d -name '*qae_class1_full12*' | sort | tail -n 1)"
DENSENET_RUN="$(find "$FINAL_ROOT" -maxdepth 1 -type d -name '*quantum_densenet_mitop4_mcc_alpha03_06*' | sort | tail -n 1)"

test -d "$QAE_BASE"
test -d "$QAE_C0"
test -d "$QAE_C1"
test -s "$DENSENET_RUN/predictions_all_splits.csv"

python scripts/analyze_quantum_autoencoder_downstream.py \
  --ae-run base:"$QAE_BASE" \
  --ae-run class0:"$QAE_C0" \
  --ae-run class1:"$QAE_C1" \
  --densenet-predictions "$DENSENET_RUN/predictions_all_splits.csv" \
  --output-root "$DOWNSTREAM_ROOT" \
  --tag qae_default_valf1_with_mitop4_mcc_logits \
  --max-embedding-components 32 \
  --allow-test \
  --n-bootstrap 1000 \
  2>&1 | tee "$LOG_ROOT/qae_downstream.log"

DOWNSTREAM_DIR="$(find "$DOWNSTREAM_ROOT" -maxdepth 1 -type d -name '*qae_base_class01*' | sort | tail -n 1)"
test -s "$DOWNSTREAM_DIR/metrics_train_val_test.csv"
test -s "$DOWNSTREAM_DIR/predictions_all_splits.csv"
test -s "$DOWNSTREAM_DIR/figures/qae_downstream_selected_roc_pr.png"
find "$DOWNSTREAM_DIR" -type f | sort > "$DOWNSTREAM_DIR/artifact_index.txt"
cat > "$OUT_ROOT/PHASE_DOWNSTREAM_DEFAULT_DONE.txt" <<EOF
RUN_ID=$RUN_ID
DOWNSTREAM_DIR=$DOWNSTREAM_DIR
FINISHED_AT=$(date -Iseconds)
EOF
sync
```


## 8b. QAE downstream SVM RBF selected by validation ROC-AUC

This is post-hoc but still validation-only for model/threshold selection. It
trains the same downstream grid, restricts selection to `svm_rbf`, ranks by
`val_roc_auc -> val_f1 -> val_mcc -> val_pr_auc`, and evaluates test once.

```bash
%%bash
set -euo pipefail
cd /content/qcnn_quantum_final_work
source quantum_final_env.sh
mkdir -p "$DOWNSTREAM_ROOT" "$LOG_ROOT"

test -s "$OUT_ROOT/PHASE_DOWNSTREAM_DEFAULT_DONE.txt"

QAE_BASE="$(find "$QAE_ROOT" -maxdepth 1 -type d -name '*qae_base_full12*' | sort | tail -n 1)"
QAE_C0="$(find "$QAE_ROOT" -maxdepth 1 -type d -name '*qae_class0_full12*' | sort | tail -n 1)"
QAE_C1="$(find "$QAE_ROOT" -maxdepth 1 -type d -name '*qae_class1_full12*' | sort | tail -n 1)"
DENSENET_RUN="$(find "$FINAL_ROOT" -maxdepth 1 -type d -name '*quantum_densenet_mitop4_mcc_alpha03_06*' | sort | tail -n 1)"

python scripts/analyze_quantum_autoencoder_downstream.py \
  --ae-run base:"$QAE_BASE" \
  --ae-run class0:"$QAE_C0" \
  --ae-run class1:"$QAE_C1" \
  --densenet-predictions "$DENSENET_RUN/predictions_all_splits.csv" \
  --output-root "$DOWNSTREAM_ROOT" \
  --tag qae_svm_rbf_valroc_with_mitop4_mcc_logits \
  --max-embedding-components 32 \
  --selection-model svm_rbf \
  --selection-order val_roc_auc,val_f1,val_mcc,val_pr_auc \
  --allow-test \
  --n-bootstrap 1000 \
  2>&1 | tee "$LOG_ROOT/qae_downstream_svm_rbf_valroc.log"

DOWNSTREAM_RBF_DIR="$(find "$DOWNSTREAM_ROOT" -maxdepth 1 -type d -name '*qae_svm_rbf_valroc*' | sort | tail -n 1)"
test -s "$DOWNSTREAM_RBF_DIR/selected_model.json"
test -s "$DOWNSTREAM_RBF_DIR/metrics_train_val_test.csv"
test -s "$DOWNSTREAM_RBF_DIR/predictions_all_splits.csv"
test -s "$DOWNSTREAM_RBF_DIR/figures/qae_downstream_selected_roc_pr.png"
test -s "$DOWNSTREAM_RBF_DIR/figures/qae_downstream_selected_validation_threshold_sweep.png"
find "$DOWNSTREAM_RBF_DIR" -type f | sort > "$DOWNSTREAM_RBF_DIR/artifact_index.txt"
cat > "$OUT_ROOT/PHASE_DOWNSTREAM_SVM_RBF_DONE.txt" <<EOF
RUN_ID=$RUN_ID
DOWNSTREAM_RBF_DIR=$DOWNSTREAM_RBF_DIR
FINISHED_AT=$(date -Iseconds)
EOF
sync
```

## 9. Final bundle inside Drive

```bash
%%bash
set -euo pipefail
cd /content/qcnn_quantum_final_work
source quantum_final_env.sh

find "$OUT_ROOT" -maxdepth 3 -type f | sort > "$OUT_ROOT/final_artifact_index.txt"
du -ah "$OUT_ROOT" | sort -h > "$OUT_ROOT/final_size_summary.txt"
cp quantum_final_env.sh "$OUT_ROOT/quantum_final_env.sh"
sync

echo "OUT_ROOT=$OUT_ROOT"
ls -lh "$OUT_ROOT"
```

Do not close the runtime until `final_artifact_index.txt`, phase markers, logs and all run dirs
are visible under `/content/drive/MyDrive/qcnn_quantum_final_${RUN_ID}`.
""", encoding="utf-8")
    return path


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
    tmp_requirements = write_requirements(REPO_ROOT)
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
            for extra in [tmp_readme, tmp_requirements]:
                add_path(zf, extra)
                manifest.append({"path": extra.name, "status": "included", "files": 1})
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
        tmp_requirements.unlink(missing_ok=True)
    print(f"Wrote {args.zip_path}")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
