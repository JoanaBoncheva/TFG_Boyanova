"""Analyze AE auxiliary features with selected DenseNet augmentation models.

The script is intentionally downstream-only: AE runs must already exist, and
external Mendeley rows are never used as supervised train/validation/test rows.
Test metrics are exported only when --allow-test is passed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results_grouped_autoencoder_downstream"
SELECTED_DENSENET_MODELS = ("offline_classic_aug", "offline_minority_balance_aug")
AE_SPLITS = ("train", "val", "test")
C_GRID = (0.01, 0.1, 1.0, 10.0)


@dataclass(frozen=True)
class AERun:
    label: str
    path: Path
    rows: pd.DataFrame
    embeddings: np.ndarray
    validation: dict[str, Any]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ae-run",
        action="append",
        default=[],
        help="AE run as LABEL=/path/to/run. Expected labels: AE_base, AE_external_unsup.",
    )
    parser.add_argument(
        "--densenet-predictions-csv",
        type=Path,
        default=None,
        help="CSV with all DenseNet predictions, e.g. predictions_all_runs_all_splits.csv from Colab analysis.",
    )
    parser.add_argument(
        "--densenet-run-dir",
        action="append",
        type=Path,
        default=[],
        help="Alternative to --densenet-predictions-csv. May be passed multiple times.",
    )
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default="")
    parser.add_argument("--max-embedding-components", type=int, default=16)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.model = args.model or list(SELECTED_DENSENET_MODELS)
    return args


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and math.isnan(value):
        return None
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


def _safe_tag(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("_") or "run"


def output_dir_for(args: argparse.Namespace) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = _safe_tag(args.tag) if args.tag else "run"
    return args.output_root / f"{stamp}_ae_densenet_downstream_{tag}"


def parse_label_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"--ae-run must be LABEL=/path, got: {value}")
    label, raw_path = value.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"AE label is empty in --ae-run {value}")
    return label, Path(raw_path).expanduser()


def _truthy_not_nan(value: Any) -> bool:
    text = str(value).strip()
    return text != "" and text.lower() not in {"nan", "none", "null"}


def make_join_key(df: pd.DataFrame) -> pd.Series:
    if "ref" in df.columns:
        ref = df["ref"].astype(str).str.strip()
    else:
        ref = pd.Series([""] * len(df), index=df.index)
    if "filename" in df.columns:
        filename = df["filename"].astype(str).str.strip()
    else:
        filename = pd.Series([""] * len(df), index=df.index)
    key = ref.where(ref.map(_truthy_not_nan), filename)
    return key.astype(str)


def load_ae_run(label: str, run_dir: Path, include_test: bool) -> AERun:
    validation: dict[str, Any] = {"label": label, "run_dir": str(run_dir), "exists": run_dir.exists()}
    if not run_dir.exists():
        return AERun(label, run_dir, pd.DataFrame(), np.empty((0, 0), dtype=np.float32), validation)

    frames: list[pd.DataFrame] = []
    embeddings_by_id: dict[str, np.ndarray] = {}
    splits = ["train", "val"] + (["test"] if include_test else [])
    missing: list[str] = []
    external_rows = 0
    principal_rows = 0

    for split in splits:
        recon_path = run_dir / f"reconstruction_by_case_{split}.csv"
        meta_path = run_dir / f"embeddings_{split}_metadata.csv"
        emb_path = run_dir / f"embeddings_{split}.npz"
        split_missing: list[str] = []
        for expected in (recon_path, meta_path, emb_path):
            if not expected.exists():
                split_missing.append(str(expected))
        if split_missing:
            missing.extend(split_missing)
            continue
        recon = pd.read_csv(recon_path)
        meta = pd.read_csv(meta_path)
        embeddings = np.load(emb_path)["embeddings"].astype(np.float32)
        if len(meta) != embeddings.shape[0]:
            raise ValueError(f"Embedding metadata length mismatch for {label} {split}: {len(meta)} vs {embeddings.shape[0]}")
        for idx, row in meta.reset_index(drop=True).iterrows():
            embeddings_by_id[str(row.get("ae_row_id", ""))] = embeddings[idx]
        recon["split"] = split
        frames.append(recon)

    validation["missing_required_files"] = missing
    if not frames:
        return AERun(label, run_dir, pd.DataFrame(), np.empty((0, 0), dtype=np.float32), validation)

    rows = pd.concat(frames, ignore_index=True, sort=False)
    if "ae_source" not in rows.columns:
        rows["ae_source"] = ""
    external_rows = int((rows["ae_source"] == "external_mendeley_auto_good").sum())
    rows = rows[rows["ae_source"] == "principal_roi"].copy()
    principal_rows = len(rows)
    rows["join_key"] = make_join_key(rows)
    rows["principal_label"] = pd.to_numeric(rows["principal_label"], errors="coerce")
    rows = rows[rows["principal_label"].notna()].copy()
    rows["principal_label"] = rows["principal_label"].astype(int)
    rows["ae_label"] = label
    rows["ae_index"] = np.arange(len(rows))

    ordered_embeddings = []
    missing_embeddings = []
    for _, row in rows.iterrows():
        ae_row_id = str(row.get("ae_row_id", ""))
        embedding = embeddings_by_id.get(ae_row_id)
        if embedding is None:
            missing_embeddings.append(ae_row_id)
            continue
        ordered_embeddings.append(embedding)
    if missing_embeddings:
        raise ValueError(f"Missing embeddings for AE rows in {label}: {missing_embeddings[:5]}")
    embedding_matrix = np.stack(ordered_embeddings).astype(np.float32) if ordered_embeddings else np.empty((0, 0), dtype=np.float32)

    validation.update(
        {
            "principal_rows_for_supervised_downstream": principal_rows,
            "external_rows_seen_and_excluded": external_rows,
            "embedding_dim": int(embedding_matrix.shape[1]) if embedding_matrix.size else 0,
            "splits": rows["split"].value_counts().to_dict() if not rows.empty else {},
        }
    )
    return AERun(label, run_dir, rows.reset_index(drop=True), embedding_matrix, validation)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_predictions_from_run_dir(run_dir: Path) -> pd.DataFrame:
    config_path = run_dir / "config.json"
    config = _read_json(config_path) if config_path.exists() else {}
    model_key = str(config.get("strategy", run_dir.name))
    all_path = run_dir / "predictions_all_splits.csv"
    if all_path.exists():
        df = pd.read_csv(all_path)
    else:
        frames = []
        for split in AE_SPLITS:
            path = run_dir / f"predictions_{split}.csv"
            if path.exists():
                frame = pd.read_csv(path)
                frame["split_eval"] = split
                frames.append(frame)
        if not frames:
            raise FileNotFoundError(f"No DenseNet prediction files found in {run_dir}")
        df = pd.concat(frames, ignore_index=True, sort=False)
    df["model_key"] = model_key
    return df


def load_densenet_predictions(args: argparse.Namespace) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    validation: dict[str, Any] = {
        "densenet_predictions_csv": str(args.densenet_predictions_csv) if args.densenet_predictions_csv else None,
        "densenet_run_dirs": [str(path) for path in args.densenet_run_dir],
    }
    if args.densenet_predictions_csv is not None:
        if not args.densenet_predictions_csv.exists():
            validation["missing_densenet_predictions"] = True
            return None, validation
        df = pd.read_csv(args.densenet_predictions_csv)
    elif args.densenet_run_dir:
        df = pd.concat([_load_predictions_from_run_dir(path) for path in args.densenet_run_dir], ignore_index=True, sort=False)
    else:
        validation["missing_densenet_predictions"] = True
        return None, validation

    if "split_eval" not in df.columns:
        if "split" not in df.columns:
            raise ValueError("DenseNet predictions need split_eval or split column")
        df["split_eval"] = df["split"].astype(str)
    if "model_key" not in df.columns:
        raise ValueError("DenseNet predictions need model_key column")
    required = {"label", "prob_class_1"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"DenseNet predictions missing required columns: {missing}")
    df = df.copy()
    df["join_key"] = make_join_key(df)
    df["label"] = df["label"].astype(int)
    df["prob_class_1"] = df["prob_class_1"].astype(float)
    if "pred" not in df.columns:
        df["pred"] = (df["prob_class_1"] >= 0.5).astype(int)
    df["pred"] = df["pred"].astype(int)
    validation["prediction_rows"] = int(len(df))
    validation["models_present"] = sorted(df["model_key"].astype(str).unique().tolist())
    validation["splits_present"] = sorted(df["split_eval"].astype(str).unique().tolist())
    return df, validation


def safe_roc_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    return float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) > 1 else float("nan")


def safe_pr_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    return float(average_precision_score(y_true, prob)) if len(np.unique(y_true)) > 1 else float("nan")


def metric_row(y_true: np.ndarray, pred: np.ndarray, prob: np.ndarray) -> dict[str, Any]:
    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=labels).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)) if len(np.unique(pred)) > 1 or len(np.unique(y_true)) > 1 else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "roc_auc": safe_roc_auc(y_true, prob),
        "pr_auc": safe_pr_auc(y_true, prob),
    }


def split_rank(metrics: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(metrics.get("mcc", float("nan"))),
        float(metrics.get("f1", float("nan"))),
        float(metrics.get("pr_auc", float("nan"))),
    )


def build_joined_table(ae_run: AERun, predictions: pd.DataFrame, model_key: str, include_test: bool) -> tuple[pd.DataFrame, np.ndarray]:
    pred = predictions[predictions["model_key"].astype(str) == model_key].copy()
    if pred.empty:
        raise ValueError(f"No DenseNet predictions available for model {model_key}")
    allowed_splits = ["train", "val"] + (["test"] if include_test else [])
    pred = pred[pred["split_eval"].astype(str).isin(allowed_splits)].copy()
    ae = ae_run.rows[ae_run.rows["split"].astype(str).isin(allowed_splits)].copy()
    ae["_ae_index_original"] = np.arange(len(ae))
    joined = pred.merge(
        ae,
        left_on=["join_key", "split_eval"],
        right_on=["join_key", "split"],
        how="inner",
        suffixes=("_densenet", "_ae"),
    )
    if joined.empty:
        raise ValueError(f"No joined AE/DenseNet rows for {ae_run.label} and {model_key}")
    label_mismatch = joined["label"].astype(int).to_numpy() != joined["principal_label"].astype(int).to_numpy()
    if label_mismatch.any():
        raise ValueError(f"Label mismatch after join for {ae_run.label} and {model_key}: {int(label_mismatch.sum())} rows")
    embedding_indices = joined["ae_index"].astype(int).to_numpy()
    embeddings = ae_run.embeddings[embedding_indices]
    return joined.reset_index(drop=True), embeddings


def prepare_feature_sets(joined: pd.DataFrame, embeddings: np.ndarray, max_components: int) -> dict[str, np.ndarray]:
    dense = joined[["prob_class_1"]].astype(float).to_numpy()
    recon_cols = ["recon_mse", "recon_mae", "recon_max_abs"]
    recon = joined[recon_cols].astype(float).to_numpy()
    features = {"dense_recon_logreg": np.hstack([dense, recon])}

    train_mask = joined["split_eval"].astype(str).to_numpy() == "train"
    n_components = min(max_components, embeddings.shape[1], int(train_mask.sum()) - 1)
    if n_components >= 1:
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(embeddings[train_mask])
        pca = PCA(n_components=n_components, random_state=20260603)
        pca.fit(train_scaled)
        emb_pca = pca.transform(scaler.transform(embeddings))
        features[f"dense_recon_embedpca{n_components}_logreg"] = np.hstack([dense, recon, emb_pca])
    return features


def evaluate_dense_only(joined: pd.DataFrame, ae_label: str, model_key: str, include_test: bool) -> list[dict[str, Any]]:
    rows = []
    allowed_splits = ["train", "val"] + (["test"] if include_test else [])
    for split in allowed_splits:
        part = joined[joined["split_eval"].astype(str) == split]
        if part.empty:
            continue
        metrics = metric_row(
            part["label"].astype(int).to_numpy(),
            part["pred"].astype(int).to_numpy(),
            part["prob_class_1"].astype(float).to_numpy(),
        )
        rows.append({"ae_label": ae_label, "model_key": model_key, "feature_set": "densenet_only", "classifier": "fixed_threshold", "C": "", "selected": True, "split": split, **metrics})
    return rows


def evaluate_logreg_feature_set(joined: pd.DataFrame, feature_set: str, X: np.ndarray, ae_label: str, model_key: str, include_test: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    split_values = joined["split_eval"].astype(str).to_numpy()
    y = joined["label"].astype(int).to_numpy()
    train_mask = split_values == "train"
    val_mask = split_values == "val"
    if train_mask.sum() < 2 or val_mask.sum() < 1:
        raise ValueError(f"Not enough train/val rows for {ae_label} {model_key} {feature_set}")

    candidates = []
    for c_value in C_GRID:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c_value, class_weight="balanced", max_iter=2000, solver="liblinear", random_state=20260603),
        )
        clf.fit(X[train_mask], y[train_mask])
        val_prob = clf.predict_proba(X[val_mask])[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        val_metrics = metric_row(y[val_mask], val_pred, val_prob)
        candidates.append((split_rank(val_metrics), c_value, clf, val_metrics))
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, best_c, best_clf, best_val_metrics = candidates[0]

    rows = []
    allowed_splits = ["train", "val"] + (["test"] if include_test else [])
    for split in allowed_splits:
        mask = split_values == split
        if not mask.any():
            continue
        prob = best_clf.predict_proba(X[mask])[:, 1]
        pred = (prob >= 0.5).astype(int)
        metrics = metric_row(y[mask], pred, prob)
        rows.append({"ae_label": ae_label, "model_key": model_key, "feature_set": feature_set, "classifier": "logistic_regression", "C": best_c, "selected": True, "split": split, **metrics})

    selected = {
        "ae_label": ae_label,
        "model_key": model_key,
        "feature_set": feature_set,
        "classifier": "logistic_regression",
        "selected_C": best_c,
        "val_mcc": best_val_metrics["mcc"],
        "val_f1": best_val_metrics["f1"],
        "val_pr_auc": best_val_metrics["pr_auc"],
    }
    return rows, selected


def run_analysis(args: argparse.Namespace, output_dir: Path, ae_runs: list[AERun], predictions: pd.DataFrame) -> dict[str, Any]:
    metric_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    feature_tables: list[dict[str, str]] = []

    for ae_run in ae_runs:
        for model_key in args.model:
            joined, embeddings = build_joined_table(ae_run, predictions, model_key, args.allow_test)
            keep_cols = [
                "model_key",
                "split_eval",
                "join_key",
                "label",
                "pred",
                "prob_class_1",
                "ae_label",
                "ae_row_id",
                "ae_source",
                "principal_label",
                "recon_mse",
                "recon_mae",
                "recon_max_abs",
            ]
            out_features = output_dir / f"combined_features_{ae_run.label}_{model_key}.csv"
            joined[[col for col in keep_cols if col in joined.columns]].to_csv(out_features, index=False)
            feature_tables.append({"ae_label": ae_run.label, "model_key": model_key, "path": str(out_features), "rows": str(len(joined))})
            metric_rows.extend(evaluate_dense_only(joined, ae_run.label, model_key, args.allow_test))
            for feature_set, X in prepare_feature_sets(joined, embeddings, args.max_embedding_components).items():
                rows, selected = evaluate_logreg_feature_set(joined, feature_set, X, ae_run.label, model_key, args.allow_test)
                metric_rows.extend(rows)
                selected_rows.append(selected)

    metric_path = output_dir / "downstream_metric_table.csv"
    pd.DataFrame(metric_rows).to_csv(metric_path, index=False)
    selected_path = output_dir / "selected_downstream_models.csv"
    pd.DataFrame(selected_rows).to_csv(selected_path, index=False)
    manifest_path = output_dir / "manifest_outputs.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["artifact", "description", "selection_role"])
        writer.writeheader()
        writer.writerow({"artifact": "analysis_config.json", "description": "frozen downstream configuration", "selection_role": "audit"})
        writer.writerow({"artifact": "input_validation_summary.json", "description": "input availability and anti-leakage counts", "selection_role": "audit"})
        writer.writerow({"artifact": "downstream_metric_table.csv", "description": "DenseNet-only and AE-augmented downstream metrics", "selection_role": "validation_only_or_final_test_once"})
        writer.writerow({"artifact": "selected_downstream_models.csv", "description": "logistic models selected by validation ranking", "selection_role": "validation_only"})
        for item in feature_tables:
            writer.writerow({"artifact": Path(item["path"]).name, "description": f"joined AE/DenseNet features for {item['ae_label']} {item['model_key']}", "selection_role": "audit"})
    return {"metric_table": str(metric_path), "selected_models": str(selected_path), "manifest_outputs": str(manifest_path), "feature_tables": feature_tables}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = output_dir_for(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    ae_label_paths = [parse_label_path(value) for value in args.ae_run]
    ae_runs = [load_ae_run(label, path, args.allow_test) for label, path in ae_label_paths]
    predictions, pred_validation = load_densenet_predictions(args)
    validation = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "allow_test": args.allow_test,
        "dry_run": args.dry_run,
        "selected_densenet_models": args.model,
        "ae_runs": [run.validation for run in ae_runs],
        "densenet_predictions": pred_validation,
        "anti_leakage": {
            "external_mendeley": "excluded from supervised downstream; only principal_roi rows with labels are joined",
            "selection": "logistic C selected on validation only",
            "test": "test rows are ignored unless --allow-test is passed",
        },
    }
    _write_json(output_dir / "input_validation_summary.json", validation)
    config = {
        "script": str(Path(__file__).resolve()),
        "ae_runs": [{"label": label, "path": str(path)} for label, path in ae_label_paths],
        "densenet_predictions_csv": str(args.densenet_predictions_csv) if args.densenet_predictions_csv else None,
        "densenet_run_dirs": [str(path) for path in args.densenet_run_dir],
        "selected_densenet_models": args.model,
        "max_embedding_components": args.max_embedding_components,
        "allow_test": args.allow_test,
        "dry_run": args.dry_run,
    }
    _write_json(output_dir / "analysis_config.json", config)

    if args.dry_run:
        print(json.dumps({"output_dir": str(output_dir), "validation": validation}, indent=2, ensure_ascii=False, default=_json_default))
        return 0
    if predictions is None:
        raise SystemExit("DenseNet predictions are required unless --dry-run is used.")
    empty_ae = [run.label for run in ae_runs if run.rows.empty]
    if empty_ae:
        raise SystemExit(f"AE runs missing required outputs or rows: {empty_ae}")

    outputs = run_analysis(args, output_dir, ae_runs, predictions)
    print(json.dumps({"output_dir": str(output_dir), "outputs": outputs}, indent=2, ensure_ascii=False, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
