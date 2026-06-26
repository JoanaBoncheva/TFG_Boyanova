"""Paired bootstrap for final grouped DenseNet augmentation test metrics.

This script is analysis-only. It reads `predictions_test.csv` from the Colab
suite zip, keeps the same resampled test indices across strategies, and writes
small CSV/JSON summaries. It does not train, tune, or alter the source zip.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE_ZIP = REPO_ROOT / "training_augmentedcolab" / "final_grouped_densenet_aug-20260602T134009Z-3-001.zip"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "docs" / "auditoria" / "diagnostics_aug_final_colab" / "bootstrap"

STRATEGIES: tuple[tuple[str, str], ...] = (
    ("no_aug", "Sin augmentacion"),
    ("online_aug", "Augmentacion online"),
    ("offline_classic_aug", "Augmentacion offline clasica"),
    ("offline_minority_balance_aug", "Balanceo minoritario offline"),
)

METRICS = ("accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc", "pr_auc")


@dataclass(frozen=True)
class StrategyPredictions:
    key: str
    label: str
    frame: pd.DataFrame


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


def _find_prediction_member(zf: zipfile.ZipFile, strategy: str) -> str:
    suffix = f"_{strategy}/predictions_test.csv"
    matches = [name for name in zf.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one predictions_test.csv for {strategy}, found {len(matches)}")
    return matches[0]


def _read_csv_member(zf: zipfile.ZipFile, member: str) -> pd.DataFrame:
    with zf.open(member) as fh:
        return pd.read_csv(io.BytesIO(fh.read()))


def load_predictions(suite_zip: Path) -> list[StrategyPredictions]:
    predictions: list[StrategyPredictions] = []
    with zipfile.ZipFile(suite_zip) as zf:
        for key, label in STRATEGIES:
            member = _find_prediction_member(zf, key)
            df = _read_csv_member(zf, member)
            df["ref"] = df["ref"].astype(str)
            df["label"] = df["label"].astype(int)
            df["pred"] = df["pred"].astype(int)
            df["prob_class_1"] = df["prob_class_1"].astype(float)
            predictions.append(StrategyPredictions(key=key, label=label, frame=df.sort_values("ref").reset_index(drop=True)))
    return predictions


def validate_pairing(predictions: list[StrategyPredictions]) -> pd.DataFrame:
    base = predictions[0].frame[["ref", "label"]].copy()
    for item in predictions[1:]:
        current = item.frame[["ref", "label"]].copy()
        if not base.equals(current):
            merged = base.merge(current, on="ref", how="outer", suffixes=("_base", f"_{item.key}"), indicator=True)
            bad = merged[merged["_merge"].ne("both") | merged["label_base"].ne(merged[f"label_{item.key}"])]
            raise ValueError(f"Test predictions are not paired for {item.key}; first mismatches:\n{bad.head()}")
    return base


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    accuracy = float((tp + tn) / len(y_true)) if len(y_true) else float("nan")
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    sensitivity = float(tp / (tp + fn)) if (tp + fn) else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    f1 = float((2 * precision * sensitivity) / (precision + sensitivity)) if (precision + sensitivity) else 0.0
    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else 0.0
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        roc_auc = float("nan")
    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except ValueError:
        pr_auc = float("nan")
    return {
        "accuracy": accuracy,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "mcc": mcc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float, int]:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan"), float("nan"), 0
    return (
        float(np.quantile(finite, alpha / 2.0)),
        float(np.quantile(finite, 1.0 - alpha / 2.0)),
        int(len(finite)),
    )


def run_bootstrap(
    predictions: list[StrategyPredictions],
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    paired = validate_pairing(predictions)
    y_true = paired["label"].to_numpy(dtype=int)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    sample_indices = rng.integers(0, n, size=(n_bootstrap, n))

    point_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    distributions: dict[str, dict[str, np.ndarray]] = {}

    for item in predictions:
        y_pred = item.frame["pred"].to_numpy(dtype=int)
        y_prob = item.frame["prob_class_1"].to_numpy(dtype=float)
        point = binary_metrics(y_true, y_pred, y_prob)
        distributions[item.key] = {metric: np.empty(n_bootstrap, dtype=float) for metric in METRICS}
        for metric, value in point.items():
            point_rows.append({"model_key": item.key, "model_label": item.label, "metric": metric, "point_estimate": value})

        for b, idx in enumerate(sample_indices):
            boot = binary_metrics(y_true[idx], y_pred[idx], y_prob[idx])
            for metric in METRICS:
                distributions[item.key][metric][b] = boot[metric]

        for metric in METRICS:
            low, high, valid = ci(distributions[item.key][metric])
            ci_rows.append(
                {
                    "model_key": item.key,
                    "model_label": item.label,
                    "metric": metric,
                    "point_estimate": point[metric],
                    "bootstrap_mean": float(np.nanmean(distributions[item.key][metric])),
                    "ci95_low": low,
                    "ci95_high": high,
                    "n_bootstrap": int(n_bootstrap),
                    "n_bootstrap_valid": valid,
                }
            )

    delta_rows: list[dict[str, Any]] = []
    point_df = pd.DataFrame(point_rows)
    for a, b in combinations(predictions, 2):
        for metric in METRICS:
            a_values = distributions[a.key][metric]
            b_values = distributions[b.key][metric]
            delta = a_values - b_values
            low, high, valid = ci(delta)
            point_a = float(point_df[(point_df["model_key"].eq(a.key)) & (point_df["metric"].eq(metric))]["point_estimate"].iloc[0])
            point_b = float(point_df[(point_df["model_key"].eq(b.key)) & (point_df["metric"].eq(metric))]["point_estimate"].iloc[0])
            finite_delta = delta[np.isfinite(delta)]
            delta_rows.append(
                {
                    "model_a": a.key,
                    "model_a_label": a.label,
                    "model_b": b.key,
                    "model_b_label": b.label,
                    "metric": metric,
                    "point_delta_a_minus_b": point_a - point_b,
                    "bootstrap_mean_delta": float(np.nanmean(delta)),
                    "ci95_low": low,
                    "ci95_high": high,
                    "p_delta_gt_0": float((finite_delta > 0).mean()) if len(finite_delta) else float("nan"),
                    "n_bootstrap_valid": valid,
                }
            )

    ci_df = pd.DataFrame(ci_rows)
    delta_df = pd.DataFrame(delta_rows)

    tradeoff_rows: list[dict[str, Any]] = []
    for item in predictions:
        row: dict[str, Any] = {"model_key": item.key, "model_label": item.label}
        for metric in ("f1", "mcc", "sensitivity", "specificity", "roc_auc", "pr_auc"):
            metric_row = ci_df[(ci_df["model_key"].eq(item.key)) & (ci_df["metric"].eq(metric))].iloc[0]
            row[metric] = float(metric_row["point_estimate"])
            row[f"{metric}_ci95"] = f"[{metric_row['ci95_low']:.3f}, {metric_row['ci95_high']:.3f}]"
        tradeoff_rows.append(row)
    tradeoff_df = pd.DataFrame(tradeoff_rows)

    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_test_cases": n,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "paired_by": "ref",
        "class_counts": {str(k): int(v) for k, v in zip(*np.unique(y_true, return_counts=True))},
        "interpretation": (
            "Intervals are descriptive paired bootstrap intervals over the fixed test set. "
            "They quantify sampling instability; they do not turn post-hoc test comparisons into model selection."
        ),
    }
    return ci_df, delta_df, tradeoff_df, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-zip", type=Path, default=DEFAULT_SUITE_ZIP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260602)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.suite_zip.exists():
        raise FileNotFoundError(args.suite_zip)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions = load_predictions(args.suite_zip)
    ci_df, delta_df, tradeoff_df, summary = run_bootstrap(predictions, n_bootstrap=args.n_bootstrap, seed=args.seed)

    ci_df.to_csv(args.output_dir / "paired_bootstrap_metric_ci.csv", index=False)
    delta_df.to_csv(args.output_dir / "paired_bootstrap_pairwise_deltas.csv", index=False)
    tradeoff_df.to_csv(args.output_dir / "model_tradeoff_summary_with_ci.csv", index=False)
    (args.output_dir / "paired_bootstrap_summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote bootstrap outputs to {args.output_dir}")
    print(tradeoff_df.to_string(index=False))


if __name__ == "__main__":
    main()

