"""Final grouped-split DenseNet121 training for predefined augmentation strategies.

This runner is intentionally a final-evaluation entrypoint, not an Optuna
runner. It never rebuilds the split, never uses test for training/scheduler/
early-stopping/checkpoint selection, and evaluates test only once after loading
the best validation checkpoint for the selected predefined strategy.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

cv2.setNumThreads(0)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_manifest_loader import load_grouped_manifest  # noqa: E402
from parteclasica.grouped_splits import validate_group_split  # noqa: E402
from scripts.optuna_grouped_densenet_aug import (  # noqa: E402
    DEFAULT_MANIFEST,
    SELECTION_ORDER,
    STRATEGIES,
    _build_online_transform,
    _class_counts,
    _limit_split_for_smoke,
    _load_split_arrays,
    _make_loader,
    _prepare_experiment_data,
    _safe_tag,
)


DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results_grouped_densenet_aug_final"
DEFAULT_KNOWN_OPTUNA_ROOT = REPO_ROOT / "optuna_results" / "grouped_densenet_aug"
MODEL_NAME = "DenseNet121Optuna"
TARGET_LAYER_GRADCAM = "densenet.features.denseblock4"

OPTUNA_VAL_RESULTS: dict[str, dict[str, Any]] = {
    "no_aug": {
        "val_mcc": 0.393762,
        "val_f1": 0.650000,
        "val_pr_auc": 0.569089,
        "loss": "focal",
        "weighted_sampler_effective": True,
    },
    "online_aug": {
        "val_mcc": 0.424772,
        "val_f1": 0.666667,
        "val_pr_auc": 0.593455,
        "loss": "focal",
        "weighted_sampler_effective": True,
    },
    "offline_classic_aug": {
        "val_mcc": 0.479928,
        "val_f1": 0.694444,
        "val_pr_auc": 0.746331,
        "loss": "focal",
        "weighted_sampler_effective": True,
    },
    "offline_minority_balance_aug": {
        "val_mcc": 0.482027,
        "val_f1": 0.688525,
        "val_pr_auc": 0.662402,
        "loss": "focal",
        "weighted_sampler_effective": False,
    },
}

KNOWN_OPTUNA_PARAMS: dict[str, dict[str, Any]] = {
    "no_aug": {
        "dropout_rate": 0.6527755873713503,
        "learning_rate": 0.004613905588910228,
        "batch_size": 16,
        "weight_decay": 0.00010407812157910418,
        "loss": "focal",
        "focal_alpha": 0.7000000000000001,
        "focal_gamma": 4.0,
        "fixed_unfreeze_blocks": 0,
        "fixed_apply_clahe": False,
        "fixed_model": MODEL_NAME,
        "selection_order": list(SELECTION_ORDER),
        "best_trial_number": 11,
        "best_epoch": 11,
        "weighted_sampler_effective": True,
        "params_source_note": "Provided from Colab/Drive best_params.json by user; selected by validation only.",
    },
    "online_aug": {
        "dropout_rate": 0.6945007861542728,
        "learning_rate": 0.0001751403821232815,
        "batch_size": 16,
        "weight_decay": 0.00025687095726779934,
        "loss": "focal",
        "focal_alpha": 0.6,
        "focal_gamma": 0.5,
        "fixed_unfreeze_blocks": 0,
        "fixed_apply_clahe": False,
        "fixed_model": MODEL_NAME,
        "selection_order": list(SELECTION_ORDER),
        "best_trial_number": 16,
        "best_epoch": 31,
        "weighted_sampler_effective": True,
        "params_source_note": "Provided from Colab/Drive best_params.json by user; selected by validation only.",
    },
    "offline_classic_aug": {
        "dropout_rate": 0.4653722512736956,
        "learning_rate": 5.440034506053284e-05,
        "batch_size": 8,
        "weight_decay": 0.0113605591869723,
        "loss": "focal",
        "focal_alpha": 0.7,
        "focal_gamma": 3.0,
        "fixed_unfreeze_blocks": 0,
        "fixed_apply_clahe": False,
        "fixed_model": MODEL_NAME,
        "best_trial_number": 17,
        "best_epoch": 12,
        "weighted_sampler_effective": True,
        "params_source_note": "Provided in audit request/docs; selected by validation only.",
    },
    "offline_minority_balance_aug": {
        "dropout_rate": 0.14742526205614387,
        "learning_rate": 0.001446819245116703,
        "batch_size": 32,
        "weight_decay": 0.05810449217267719,
        "loss": "focal",
        "focal_alpha": 0.4,
        "focal_gamma": 4.0,
        "fixed_unfreeze_blocks": 0,
        "fixed_apply_clahe": False,
        "fixed_model": MODEL_NAME,
        "best_trial_number": 2,
        "best_epoch": 12,
        "weighted_sampler_effective": False,
        "params_source_note": "Provided in audit request/docs; selected by validation only.",
    },
}

MANIFEST_COLUMNS = [
    "artifact",
    "description",
    "split",
    "selection_role",
]


class MissingParamsError(RuntimeError):
    """Raised when a real final run lacks validation-selected params."""


@dataclass
class FinalData:
    X_train: np.ndarray
    y_train: np.ndarray
    metadata_train: pd.DataFrame
    X_val: np.ndarray
    y_val: np.ndarray
    metadata_val: pd.DataFrame
    X_test: np.ndarray
    y_test: np.ndarray
    metadata_test: pd.DataFrame
    grouped_manifest: pd.DataFrame
    augmentation_manifest: pd.DataFrame
    augmentation_decision: dict[str, Any]
    train_class_counts_before_aug: dict[str, int]
    train_class_counts_after_aug: dict[str, int]


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _setup_style() -> None:
    sns.set_theme(
        context="paper",
        style="whitegrid",
        font="DejaVu Sans",
        rc={
            "figure.dpi": 140,
            "savefig.dpi": 320,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.title_fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.25,
        },
    )


SPLIT_LABEL_ES = {
    "train": "Entrenamiento",
    "val": "Validacion",
    "validation": "Validacion",
    "test": "Test",
}


def _split_label(split: str) -> str:
    return SPLIT_LABEL_ES.get(split, split)


def _save_fig(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"{stem}.png", output_dir / f"{stem}.pdf"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return paths


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "si"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _read_params_json(value: str) -> tuple[dict[str, Any], str]:
    raw = value.strip()
    path = Path(raw)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), str(path)
    try:
        return json.loads(raw), "inline_json"
    except json.JSONDecodeError as exc:
        raise MissingParamsError(f"--params-json is neither an existing file nor valid JSON: {value}") from exc


def _candidate_param_files(root: Path, strategy: str) -> list[Path]:
    candidates = [
        root / f"{strategy}.json",
        root / f"{strategy}_best_params.json",
        root / strategy / "best_params.json",
    ]
    if root.exists():
        candidates.extend(sorted(root.glob(f"*{strategy}*/best_params.json")))
        candidates.extend(sorted(root.glob(f"**/{strategy}/best_params.json")))
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            unique.append(path)
            seen.add(resolved)
    return unique


def _find_grouped_params(strategy: str, roots: list[Path]) -> tuple[dict[str, Any], str] | None:
    for root in roots:
        for candidate in _candidate_param_files(root, strategy):
            if candidate.exists():
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                return payload, str(candidate)
    return None


def _normalize_params(raw_params: dict[str, Any], strategy: str, source: str) -> dict[str, Any]:
    params = dict(raw_params)

    if "dropout" in params and "dropout_rate" not in params:
        params["dropout_rate"] = params["dropout"]
    if "lr" in params and "learning_rate" not in params:
        params["learning_rate"] = params["lr"]

    if "optimizer" in params and params["optimizer"] not in {"AdamW", "adamw"}:
        raise ValueError(
            f"Params from {source} declare optimizer={params['optimizer']!r}. "
            "The grouped final DenseNet augmentation runner expects AdamW params."
        )

    required = ["dropout_rate", "learning_rate", "batch_size", "weight_decay"]
    missing = [key for key in required if key not in params]
    if missing:
        raise MissingParamsError(
            f"Params for {strategy} from {source} are missing required keys: {missing}. "
            "Do not use historical non-grouped best_params as a substitute."
        )

    params["loss"] = str(params.get("loss", OPTUNA_VAL_RESULTS[strategy]["loss"])).lower()
    if params["loss"] not in {"focal", "cross_entropy"}:
        raise ValueError(f"Unsupported loss for {strategy}: {params['loss']}")

    if params["loss"] == "focal":
        for key in ["focal_alpha", "focal_gamma"]:
            if key not in params:
                raise MissingParamsError(f"Focal params for {strategy} from {source} are missing {key}.")
    else:
        params["focal_alpha"] = None
        params["focal_gamma"] = None

    unfreeze_blocks = int(params.get("unfreeze_blocks", params.get("fixed_unfreeze_blocks", 0)))
    apply_clahe = _as_bool(params.get("apply_clahe", params.get("fixed_apply_clahe", False)))
    if unfreeze_blocks != 0:
        raise ValueError(f"Guardrail violation: unfreeze_blocks must be 0, got {unfreeze_blocks}.")
    if apply_clahe:
        raise ValueError("Guardrail violation: apply_clahe must be False for this final suite.")
    if params.get("fixed_model") not in {None, MODEL_NAME}:
        raise ValueError(f"Guardrail violation: fixed_model must be {MODEL_NAME}, got {params.get('fixed_model')}.")

    sampler_value = None
    for key in ("weighted_sampler_effective", "weighted_sampler", "sampler"):
        if key in params:
            sampler_value = _as_bool(params[key])
            break
    if sampler_value is None:
        sampler_value = bool(OPTUNA_VAL_RESULTS[strategy]["weighted_sampler_effective"])

    normalized = {
        "strategy": strategy,
        "params_source": source,
        "dropout_rate": float(params["dropout_rate"]),
        "learning_rate": float(params["learning_rate"]),
        "batch_size": int(params["batch_size"]),
        "weight_decay": float(params["weight_decay"]),
        "optimizer": "AdamW",
        "loss": params["loss"],
        "focal_alpha": None if params["focal_alpha"] is None else float(params["focal_alpha"]),
        "focal_gamma": None if params["focal_gamma"] is None else float(params["focal_gamma"]),
        "unfreeze_blocks": 0,
        "apply_clahe": False,
        "weighted_sampler_effective": bool(sampler_value),
        "weighted_sampler_reason": (
            "from_params_or_optuna_audit;"
            " sampler is train-only and never used for val/test"
        ),
        "raw_params": raw_params,
    }
    for key in ["best_trial_number", "best_epoch", "params_source_note"]:
        if key in params:
            normalized[key] = params[key]
    return normalized


def _resolve_params(args: argparse.Namespace, *, allow_missing: bool) -> dict[str, Any] | None:
    sources: list[str] = []
    if args.params_json:
        raw, source = _read_params_json(args.params_json)
        return _normalize_params(raw, args.strategy, source)

    roots = []
    if args.params_root:
        roots.append(Path(args.params_root))
    if args.known_optuna_root:
        roots.append(Path(args.known_optuna_root))
    found = _find_grouped_params(args.strategy, roots)
    if found is not None:
        raw, source = found
        return _normalize_params(raw, args.strategy, source)
    sources.extend(str(root) for root in roots)

    if args.use_known_optuna_params and args.strategy in KNOWN_OPTUNA_PARAMS:
        return _normalize_params(KNOWN_OPTUNA_PARAMS[args.strategy], args.strategy, "embedded_audit_known_params")

    message = (
        f"No complete grouped Optuna best_params were found for {args.strategy}. "
        "Pass --params-json with the Colab/Drive best_params.json, or place it under "
        f"{DEFAULT_KNOWN_OPTUNA_ROOT}/. Searched: {sources or ['no params roots']}. "
        "Values are intentionally not invented."
    )
    if allow_missing:
        print(f"PARAMS_STATUS: missing - {message}")
        return None
    raise MissingParamsError(message)


def _validate_manifest(manifest_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    manifest = load_grouped_manifest(manifest_path)
    validation_df = manifest.copy()
    validation_df["matched"] = True
    validation = validate_group_split(validation_df, "split")
    crossed_count = len(validation["crossed_groups"])
    test_crossed_count = len(validation["test_crossed_groups"])
    if validation["has_group_leakage"] or crossed_count != 0 or test_crossed_count != 0:
        raise RuntimeError(
            "Grouped manifest validation failed: "
            f"crossed_groups={crossed_count}, test_crossed_groups={test_crossed_count}."
        )
    return manifest, validation


def _effective_train_metadata(data: Any) -> pd.DataFrame:
    original = data.metadata_train.reset_index(drop=True).copy()
    original["split_eval"] = "train"
    original["is_augmented"] = False
    original["aug_type"] = "original"
    original["generation_policy"] = "original_train_manifest_row"
    original["source_manifest_index"] = np.arange(len(original), dtype=int)
    original["source_img_path"] = original["img_path"].astype(str)

    if data.augmentation_manifest.empty:
        return original

    rows: list[dict[str, Any]] = []
    for _, aug_row in data.augmentation_manifest.iterrows():
        source_idx = int(aug_row["source_manifest_index"])
        base = original.iloc[source_idx].to_dict()
        base.update(
            {
                "split_eval": "train",
                "is_augmented": True,
                "aug_type": aug_row.get("aug_type", "augmented"),
                "generation_policy": aug_row.get("generation_policy", ""),
                "source_manifest_index": source_idx,
                "source_img_path": original.iloc[source_idx]["img_path"],
                "stored_path": aug_row.get("stored_path", ""),
            }
        )
        rows.append(base)
    if not rows:
        return original
    return pd.concat([original, pd.DataFrame(rows)], ignore_index=True, sort=False)


def _prepare_final_data(args: argparse.Namespace, manifest: pd.DataFrame) -> FinalData:
    optuna_like_data = _prepare_experiment_data(args, manifest)
    X_test, y_test, metadata_test = _load_split_arrays(manifest, "test", args.target_size)
    if args.smoke:
        X_test, y_test, metadata_test = _limit_split_for_smoke(
            X_test,
            y_test,
            metadata_test,
            args.smoke_max_test,
        )
    metadata_train = _effective_train_metadata(optuna_like_data)
    metadata_val = optuna_like_data.metadata_val.reset_index(drop=True).copy()
    metadata_val["split_eval"] = "val"
    metadata_test = metadata_test.reset_index(drop=True).copy()
    metadata_test["split_eval"] = "test"
    return FinalData(
        X_train=optuna_like_data.X_train,
        y_train=optuna_like_data.y_train,
        metadata_train=metadata_train,
        X_val=optuna_like_data.X_val,
        y_val=optuna_like_data.y_val,
        metadata_val=metadata_val,
        X_test=X_test,
        y_test=y_test,
        metadata_test=metadata_test,
        grouped_manifest=manifest,
        augmentation_manifest=optuna_like_data.augmentation_manifest,
        augmentation_decision=optuna_like_data.augmentation_decision,
        train_class_counts_before_aug=optuna_like_data.train_class_counts_before_aug,
        train_class_counts_after_aug=optuna_like_data.train_class_counts_after_aug,
    )


def _create_model(params: dict[str, Any], device: Any):
    from parteclasica.models import DenseNet121Optuna

    model = DenseNet121Optuna(
        num_classes=2,
        dropout_rate=float(params["dropout_rate"]),
        unfreeze_blocks=0,
    )
    return model.to(device)


def _create_criterion(params: dict[str, Any]):
    import torch.nn as nn
    from parteclasica.models import FocalLoss

    if params["loss"] == "cross_entropy":
        return nn.CrossEntropyLoss()
    return FocalLoss(alpha=float(params["focal_alpha"]), gamma=float(params["focal_gamma"]))


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prob_class_1: np.ndarray | None,
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(value) for value in cm.ravel()]
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    if prob_class_1 is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, prob_class_1))
        out["pr_auc"] = float(average_precision_score(y_true, prob_class_1))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out


def _evaluate(model: Any, loader: Any, criterion: Any, device: Any) -> dict[str, Any]:
    import torch

    model.eval()
    total_loss = 0.0
    total_items = 0
    labels_all: list[np.ndarray] = []
    logits_all: list[np.ndarray] = []
    probs_all: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)
            batch_size = int(labels.size(0))
            total_loss += float(loss.item()) * batch_size
            total_items += batch_size
            labels_all.append(labels.detach().cpu().numpy())
            logits_all.append(logits.detach().cpu().numpy())
            probs_all.append(probs.detach().cpu().numpy())

    y_true = np.concatenate(labels_all)
    logits = np.concatenate(logits_all)
    probs = np.concatenate(probs_all)
    y_pred = probs.argmax(axis=1)
    metrics = _compute_binary_metrics(y_true, y_pred, probs[:, 1])
    metrics["loss"] = float(total_loss / total_items) if total_items else 0.0
    metrics["y_true"] = y_true
    metrics["y_pred"] = y_pred
    metrics["probs"] = probs
    metrics["logits"] = logits
    return metrics


def _train_one_epoch(model: Any, loader: Any, criterion: Any, optimizer: Any, device: Any) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch_size = int(labels.size(0))
        total_loss += float(loss.item()) * batch_size
        total_items += batch_size
    return float(total_loss / total_items) if total_items else 0.0


def _validation_rank(metrics: dict[str, Any], selection_mode: str) -> tuple[float, ...]:
    if selection_mode == "val_loss":
        return (-float(metrics["loss"]),)
    pr_auc = metrics.get("pr_auc")
    roc_auc = metrics.get("roc_auc")
    return (
        float(metrics["mcc"]),
        float(metrics["f1"]),
        float(pr_auc) if pr_auc is not None else 0.0,
        float(roc_auc) if roc_auc is not None else 0.0,
        -float(metrics["loss"]),
    )


def _metric_subset(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metrics.items()
        if key not in {"y_true", "y_pred", "probs", "logits"}
    }


def _prediction_frame(metadata: pd.DataFrame, metrics: dict[str, Any], split_eval: str) -> pd.DataFrame:
    predictions = metadata.reset_index(drop=True).copy()
    probs = metrics["probs"]
    logits = metrics["logits"]
    predictions["split_eval"] = split_eval
    predictions["pred"] = metrics["y_pred"].astype(int)
    predictions["prob_class_0"] = probs[:, 0]
    predictions["prob_class_1"] = probs[:, 1]
    predictions["logit_class_0"] = logits[:, 0]
    predictions["logit_class_1"] = logits[:, 1]
    predictions["correct"] = predictions["label"].astype(int).to_numpy() == predictions["pred"].to_numpy()
    predictions["confidence"] = predictions[["prob_class_0", "prob_class_1"]].max(axis=1)
    predictions["margin_from_0_5"] = (predictions["prob_class_1"] - 0.5).abs()
    predictions["error_type"] = np.select(
        [
            (predictions["label"].astype(int) == 0) & (predictions["pred"] == 0),
            (predictions["label"].astype(int) == 1) & (predictions["pred"] == 1),
            (predictions["label"].astype(int) == 0) & (predictions["pred"] == 1),
            (predictions["label"].astype(int) == 1) & (predictions["pred"] == 0),
        ],
        ["TN", "TP", "FP", "FN"],
        default="UNK",
    )
    return predictions


def _tb_tag(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_./-]+", "_", name).replace(".", "/")


def _add_histogram(writer: Any, tag: str, values: Any, step: int) -> None:
    import torch

    if values is None:
        return
    if isinstance(values, torch.Tensor):
        tensor = values.detach().float().cpu()
        if tensor.numel() == 0:
            return
        writer.add_histogram(tag, tensor, step)
        return
    array = np.asarray(values)
    if array.size == 0:
        return
    writer.add_histogram(tag, array.astype(np.float32), step)


def _denseblock4_activation_sample(model: Any, loader: Any, device: Any, max_batches: int) -> Any:
    import torch

    if max_batches <= 0:
        return None
    module = model.densenet.features.denseblock4
    activations: list[torch.Tensor] = []

    def hook(_module: Any, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        activations.append(output.detach().float().cpu())

    handle = module.register_forward_hook(hook)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch_idx, (inputs, _labels) in enumerate(loader):
                if batch_idx >= max_batches:
                    break
                _ = model(inputs.to(device, non_blocking=True))
    finally:
        handle.remove()
        if was_training:
            model.train()
    if not activations:
        return None
    return torch.cat([item.flatten() for item in activations])


def _log_tensorboard_epoch(
    writer: Any,
    model: Any,
    epoch: int,
    row: dict[str, Any],
    train_metrics: dict[str, Any],
    val_metrics: dict[str, Any],
    train_eval_loader: Any,
    val_loader: Any,
    device: Any,
    args: argparse.Namespace,
) -> None:
    if writer is None:
        return

    scalar_keys = [
        "lr",
        "train_loss_optim",
        "train_loss",
        "train_accuracy",
        "train_f1",
        "train_mcc",
        "train_pr_auc",
        "train_roc_auc",
        "train_sensitivity",
        "train_specificity",
        "val_loss",
        "val_accuracy",
        "val_f1",
        "val_mcc",
        "val_pr_auc",
        "val_roc_auc",
        "val_sensitivity",
        "val_specificity",
    ]
    for key in scalar_keys:
        value = row.get(key)
        if value is not None and np.isfinite(float(value)):
            writer.add_scalar(_tb_tag(key), float(value), epoch)

    if args.histogram_every <= 0 or epoch % args.histogram_every != 0:
        return

    for split, metrics in [("train", train_metrics), ("validation", val_metrics)]:
        logits = metrics.get("logits")
        probs = metrics.get("probs")
        if logits is not None:
            _add_histogram(writer, f"logits/{split}/class_0", logits[:, 0], epoch)
            _add_histogram(writer, f"logits/{split}/class_1", logits[:, 1], epoch)
        if probs is not None:
            _add_histogram(writer, f"probabilities/{split}/class_1", probs[:, 1], epoch)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        tag = _tb_tag(name)
        _add_histogram(writer, f"weights/{tag}", param, epoch)
        if param.grad is not None:
            _add_histogram(writer, f"gradients/{tag}", param.grad, epoch)

    if args.activation_histogram_batches > 0:
        train_acts = _denseblock4_activation_sample(model, train_eval_loader, device, args.activation_histogram_batches)
        val_acts = _denseblock4_activation_sample(model, val_loader, device, args.activation_histogram_batches)
        _add_histogram(writer, "activations/denseblock4/train", train_acts, epoch)
        _add_histogram(writer, "activations/denseblock4/validation", val_acts, epoch)


def _log_tensorboard_final(writer: Any, metrics_by_split: dict[str, dict[str, Any]], step: int) -> None:
    if writer is None:
        return
    for split, metrics in metrics_by_split.items():
        for key, value in _metric_subset(metrics).items():
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(float(value)):
                writer.add_scalar(f"final/{split}/{_tb_tag(key)}", float(value), step)
        logits = metrics.get("logits")
        probs = metrics.get("probs")
        if logits is not None:
            _add_histogram(writer, f"logits_final/{split}/class_0", logits[:, 0], step)
            _add_histogram(writer, f"logits_final/{split}/class_1", logits[:, 1], step)
        if probs is not None:
            _add_histogram(writer, f"probabilities_final/{split}/class_1", probs[:, 1], step)


def _cm_frame(metrics: dict[str, Any]) -> pd.DataFrame:
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=int)
    return pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"])


def _plot_history(history: pd.DataFrame, output_dir: Path, best_epoch: int, selection_mode: str) -> list[Path]:
    figures: list[Path] = []
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    axes[0].plot(history["epoch"], history["train_loss"], label="perdida entrenamiento eval", lw=1.5)
    axes[0].plot(history["epoch"], history["val_loss"], label="perdida validacion", lw=1.5)
    axes[0].plot(history["epoch"], history["train_loss_optim"], label="perdida entrenamiento optim", lw=1.0, ls=":")
    axes[0].axvline(best_epoch, color="#D55E00", lw=1.1, ls="--", label="mejor validacion")
    axes[0].set_title("Perdida")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Perdida")
    axes[0].legend(frameon=True)

    for column, label in [
        ("val_mcc", "validacion MCC"),
        ("val_f1", "validacion F1"),
        ("val_pr_auc", "validacion PR-AUC"),
        ("train_mcc", "entrenamiento MCC"),
    ]:
        if column in history:
            axes[1].plot(history["epoch"], history[column], label=label, lw=1.4)
    axes[1].axvline(best_epoch, color="#D55E00", lw=1.1, ls="--")
    axes[1].set_ylim(-0.05, 1.02)
    axes[1].set_title(f"Seleccion por validacion: {selection_mode}")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Valor")
    axes[1].legend(frameon=True)

    axes[2].plot(history["epoch"], history["lr"], label="tasa de aprendizaje", color="#0072B2", lw=1.5)
    axes[2].axvline(best_epoch, color="#D55E00", lw=1.1, ls="--")
    axes[2].set_yscale("log")
    axes[2].set_title("ReduceLROnPlateau sobre val_loss")
    axes[2].set_xlabel("Epoca")
    axes[2].set_ylabel("LR")
    axes[2].legend(frameon=True)
    fig.tight_layout()
    figures += _save_fig(fig, output_dir, "history_loss_metrics_lr")
    return figures


def _plot_confusion(metrics_by_split: dict[str, dict[str, Any]], output_dir: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4))
    for ax, split in zip(axes, ["train", "val", "test"]):
        metrics = metrics_by_split[split]
        cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=int)
        row_sum = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)
        annot = np.empty_like(cm).astype(object)
        for r in range(2):
            for c in range(2):
                annot[r, c] = f"{cm[r, c]}\n{pct[r, c] * 100:.1f}%"
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap=sns.color_palette("Blues", as_cmap=True),
            cbar=False,
            square=True,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Real 0", "Real 1"],
            linewidths=0.5,
            linecolor="white",
            ax=ax,
        )
        ax.set_title(f"{_split_label(split)}: matriz de confusion")
        ax.set_xlabel("Prediccion")
        ax.set_ylabel("Clase real")
    fig.tight_layout()
    return _save_fig(fig, output_dir, "confusion_matrices_train_val_test")


def _plot_roc_pr(predictions_by_split: dict[str, pd.DataFrame], output_dir: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    colors = {"train": "#0072B2", "val": "#009E73", "test": "#D55E00"}
    for split, df in predictions_by_split.items():
        y_true = df["label"].astype(int).to_numpy()
        prob = df["prob_class_1"].astype(float).to_numpy()
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, prob)
        precision, recall, _ = precision_recall_curve(y_true, prob)
        roc_auc = roc_auc_score(y_true, prob)
        pr_auc = average_precision_score(y_true, prob)
        label = _split_label(split)
        axes[0].plot(fpr, tpr, lw=1.6, color=colors[split], label=f"{label} AUC={roc_auc:.3f}")
        axes[1].plot(recall, precision, lw=1.6, color=colors[split], label=f"{label} AP={pr_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], color="#777777", lw=1.0, ls="--", label="azar")
    axes[0].set_title("ROC")
    axes[0].set_xlabel("Tasa de falsos positivos")
    axes[0].set_ylabel("Tasa de verdaderos positivos")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=True)
    if "test" in predictions_by_split:
        axes[1].axhline(
            predictions_by_split["test"]["label"].astype(int).mean(),
            color="#777777",
            lw=1.0,
            ls="--",
            label="prevalencia test",
        )
    axes[1].set_title("Precision-recall")
    axes[1].set_xlabel("Recall / sensibilidad")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(frameon=True)
    fig.tight_layout()
    return _save_fig(fig, output_dir, "roc_pr_curves_train_val_test")


def _plot_probability_histograms(predictions_by_split: dict[str, pd.DataFrame], output_dir: Path) -> list[Path]:
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 8.2), sharex=True)
    for ax, split in zip(axes, ["train", "val", "test"]):
        df = predictions_by_split[split].copy()
        df["real_class"] = np.where(df["label"].astype(int) == 1, "Clase 1", "Clase 0")
        sns.histplot(
            data=df,
            x="prob_class_1",
            hue="real_class",
            bins=np.linspace(0, 1, 16),
            multiple="layer",
            stat="count",
            common_norm=False,
            palette={"Clase 0": "#0072B2", "Clase 1": "#E69F00"},
            ax=ax,
        )
        ax.axvline(0.5, color="#D55E00", lw=1.0, ls="--")
        legend = ax.get_legend()
        if legend is not None:
            legend.set_title("Clase real")
        ax.set_title(f"{_split_label(split)}: P(clase 1) por clase real")
        ax.set_xlabel("P(clase 1)")
        ax.set_ylabel("Imagenes")
    fig.tight_layout()
    return _save_fig(fig, output_dir, "probability_histograms_train_val_test")


def _save_outputs(
    output_dir: Path,
    run_config: dict[str, Any],
    history: list[dict[str, Any]],
    metrics_by_split: dict[str, dict[str, Any]],
    predictions_by_split: dict[str, pd.DataFrame],
    data: FinalData,
    best_state_dict: Any,
) -> None:
    import torch

    _setup_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"

    data.grouped_manifest.to_csv(output_dir / "grouped_manifest_used.csv", index=False)
    data.augmentation_manifest.to_csv(output_dir / "augmentation_manifest_train_only.csv", index=False)

    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "history.csv", index=False)
    _write_json(output_dir / "history.json", history)

    metric_rows = []
    for split, metrics in metrics_by_split.items():
        row = {"strategy": run_config["strategy"], "split": split, **_metric_subset(metrics)}
        metric_rows.append(row)
        _write_json(output_dir / f"metrics_{split}.json", row)
        _cm_frame(metrics).to_csv(output_dir / f"confusion_matrix_{split}.csv")
    pd.DataFrame(metric_rows).to_csv(output_dir / "metrics_train_val_test.csv", index=False)
    _write_json(output_dir / "metrics_train_val_test.json", metric_rows)

    prediction_frames = []
    for split, frame in predictions_by_split.items():
        frame.to_csv(output_dir / f"predictions_{split}.csv", index=False)
        prediction_frames.append(frame)
    pd.concat(prediction_frames, ignore_index=True, sort=False).to_csv(
        output_dir / "predictions_all_splits.csv",
        index=False,
    )

    checkpoint = {
        "model_state_dict": best_state_dict,
        "config": {k: v for k, v in run_config.items() if k != "best_state_dict"},
        "best_epoch": run_config["best_epoch"],
        "best_validation_metrics": run_config["best_validation_metrics"],
    }
    torch.save(checkpoint, output_dir / "checkpoint_best_val.pt")
    torch.save(best_state_dict, output_dir / "model_state.pt")

    _write_json(output_dir / "config.json", run_config)
    figure_paths: list[Path] = []
    figure_paths += _plot_history(history_df, figures_dir, run_config["best_epoch"], run_config["selection_mode"])
    figure_paths += _plot_confusion(metrics_by_split, figures_dir)
    figure_paths += _plot_roc_pr(predictions_by_split, figures_dir)
    figure_paths += _plot_probability_histograms(predictions_by_split, figures_dir)

    manifest_rows = [
        ("config.json", "run config and guardrails", "all", "audit"),
        ("history.csv", "per-epoch train/val history; scheduler uses val_loss", "train_val", "validation_only"),
        ("checkpoint_best_val.pt", "checkpoint selected by validation only", "train_val", "validation_only"),
        ("model_state.pt", "raw model state_dict compatibility copy", "train_val", "validation_only"),
        ("metrics_train_val_test.csv", "final metrics; test computed once after best validation checkpoint", "all", "final_test_once"),
        ("predictions_all_splits.csv", "train/val/test predictions from final checkpoint", "all", "final_test_once"),
        ("grouped_manifest_used.csv", "resolved official grouped manifest", "all", "audit"),
        ("augmentation_manifest_train_only.csv", "train-only in-memory augmentation manifest", "train", "training_only"),
        ("tensorboard/", "TensorBoard event logs with scalars, weights, gradients, logits, probabilities and denseblock4 activations", "train_val_test", "posthoc_report"),
    ]
    for split in ["train", "val", "test"]:
        manifest_rows.append((f"metrics_{split}.json", f"{split} metrics", split, "final_test_once" if split == "test" else "validation_report"))
        manifest_rows.append((f"predictions_{split}.csv", f"{split} predictions", split, "final_test_once" if split == "test" else "validation_report"))
        manifest_rows.append((f"confusion_matrix_{split}.csv", f"{split} confusion matrix", split, "final_test_once" if split == "test" else "validation_report"))
    for path in figure_paths:
        manifest_rows.append((str(path.relative_to(output_dir)), "generated diagnostic figure", "all", "posthoc_report"))
    pd.DataFrame(manifest_rows, columns=MANIFEST_COLUMNS).to_csv(output_dir / "manifest_outputs.csv", index=False)

    readme = [
        "# Final grouped DenseNet augmentation run",
        "",
        f"Strategy: `{run_config['strategy']}`",
        f"Created at: {run_config['created_at']}",
        f"Best epoch: {run_config['best_epoch']}",
        f"Selection mode: `{run_config['selection_mode']}`",
        "",
        "Test was evaluated once after loading the best validation checkpoint.",
        "Test was not used for scheduler, early stopping, params, loss, sampler, thresholds or Grad-CAM target layer.",
        "",
        "Smoke runs are functional checks only, not scientific results.",
    ]
    (output_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def _run_training(args: argparse.Namespace, params: dict[str, Any], manifest: pd.DataFrame, validation: dict[str, Any]) -> Path:
    import torch

    _set_seed(args.seed)
    data = _prepare_final_data(args, manifest)
    train_transform = _build_online_transform(args.target_size) if args.strategy == "online_aug" else None
    batch_size = int(args.batch_size or params["batch_size"])

    device = torch.device("cpu" if args.force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader = _make_loader(
        data.X_train,
        data.y_train,
        batch_size,
        shuffle=True,
        weighted_sampler=bool(params["weighted_sampler_effective"]),
        num_workers=args.num_workers,
        transform=train_transform,
        seed=args.seed,
    )
    train_eval_loader = _make_loader(
        data.X_train,
        data.y_train,
        batch_size,
        shuffle=False,
        weighted_sampler=False,
        num_workers=args.num_workers,
        transform=None,
        seed=args.seed + 1_000,
    )
    val_loader = _make_loader(
        data.X_val,
        data.y_val,
        batch_size,
        shuffle=False,
        weighted_sampler=False,
        num_workers=args.num_workers,
        transform=None,
        seed=args.seed + 2_000,
    )
    test_loader = _make_loader(
        data.X_test,
        data.y_test,
        batch_size,
        shuffle=False,
        weighted_sampler=False,
        num_workers=args.num_workers,
        transform=None,
        seed=args.seed + 3_000,
    )

    model = _create_model(params, device)
    criterion = _create_criterion(params)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=max(1, args.lr_patience),
        factor=float(args.lr_factor),
        min_lr=float(args.min_lr),
    )

    run_name = args.run_name or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.strategy}_{_safe_tag(args.tag)}"
    if args.smoke and not run_name.endswith("_smoke"):
        run_name += "_smoke"
    output_dir = Path(args.output_root) / run_name
    output_dir.mkdir(parents=True, exist_ok=False)

    writer = None
    tensorboard_dir = output_dir / "tensorboard"
    if args.tensorboard_log:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(tensorboard_dir))

    run_config: dict[str, Any] = {
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "script": str(Path(__file__).resolve()),
        "strategy": args.strategy,
        "tag": args.tag,
        "output_dir": str(output_dir),
        "manifest": str(Path(args.manifest)),
        "official_split_expected": str(DEFAULT_MANIFEST),
        "model": MODEL_NAME,
        "model_config": {
            "dropout_rate": params["dropout_rate"],
            "unfreeze_blocks": 0,
            "apply_clahe": False,
        },
        "params_effective": params,
        "optimizer": "AdamW",
        "loss": params["loss"],
        "weighted_sampler_effective": bool(params["weighted_sampler_effective"]),
        "weighted_sampler_scope": "train_loader_only",
        "augmentation_decision": data.augmentation_decision,
        "target_size": args.target_size,
        "epochs_requested": args.epochs,
        "epochs_effective": args.epochs,
        "batch_size": batch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "device": str(device),
        "smoke": bool(args.smoke),
        "tensorboard": {
            "enabled": bool(args.tensorboard_log),
            "log_dir": str(tensorboard_dir),
            "histogram_every": int(args.histogram_every),
            "activation_histogram_batches": int(args.activation_histogram_batches),
            "tags": [
                "loss and validation metrics",
                "trainable weights and gradients",
                "train/validation logits and probabilities per epoch",
                "denseblock4 activation samples per epoch",
                "final train/val/test logits and probabilities",
            ],
        },
        "selection_mode": args.selection_mode,
        "selection_order": list(SELECTION_ORDER),
        "scheduler": {
            "name": "ReduceLROnPlateau",
            "monitor": "val_loss",
            "mode": "min",
            "patience": args.lr_patience,
            "factor": args.lr_factor,
            "min_lr": args.min_lr,
        },
        "early_stopping": {
            "monitor": args.selection_mode,
            "scope": "validation_only",
            "patience": args.patience,
        },
        "test_usage": (
            "single_final_evaluation_after_loading_best_validation_checkpoint;"
            " not used for training scheduler early_stopping params loss sampler thresholds strategy or gradcam_target_layer"
        ),
        "gradcam_fixed_future_config": {
            "target_layer": TARGET_LAYER_GRADCAM,
            "class_policy": "predicted_class",
            "selection_role": "posthoc_diagnostic_only",
        },
        "split_validation": {
            "split_counts": validation["split_counts"],
            "class_counts": validation["class_counts"],
            "group_counts": validation["group_counts"],
            "crossed_groups": len(validation["crossed_groups"]),
            "test_crossed_groups": len(validation["test_crossed_groups"]),
            "has_group_leakage": bool(validation["has_group_leakage"]),
        },
        "train_class_counts_before_aug": data.train_class_counts_before_aug,
        "train_class_counts_after_aug": data.train_class_counts_after_aug,
        "val_only_optuna_reference": OPTUNA_VAL_RESULTS[args.strategy],
    }

    print(f"Training strategy={args.strategy} on device={device}")
    print(f"Output dir: {output_dir}")
    print("Guardrail: val/test loaders are clean; augmentation and sampler are train-only.")

    history: list[dict[str, Any]] = []
    best_rank: tuple[float, ...] | None = None
    best_epoch = 0
    best_state_dict = None
    best_val_metrics: dict[str, Any] | None = None
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        lr_value = float(optimizer.param_groups[0]["lr"])
        train_loss_optim = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        train_metrics = _evaluate(model, train_eval_loader, criterion, device)
        val_metrics = _evaluate(model, val_loader, criterion, device)
        rank = _validation_rank(val_metrics, args.selection_mode)
        row = {
            "epoch": epoch,
            "lr": lr_value,
            "train_loss_optim": train_loss_optim,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_f1": train_metrics["f1"],
            "train_mcc": train_metrics["mcc"],
            "train_pr_auc": train_metrics["pr_auc"],
            "train_roc_auc": train_metrics["roc_auc"],
            "train_sensitivity": train_metrics["sensitivity"],
            "train_specificity": train_metrics["specificity"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_mcc": val_metrics["mcc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_sensitivity": val_metrics["sensitivity"],
            "val_specificity": val_metrics["specificity"],
            "validation_rank": list(rank),
        }
        history.append(row)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            best_val_metrics = _metric_subset(val_metrics)
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_mcc={val_metrics['mcc']:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_pr_auc={val_metrics['pr_auc']}"
        )

        _log_tensorboard_epoch(
            writer,
            model,
            epoch,
            row,
            train_metrics,
            val_metrics,
            train_eval_loader,
            val_loader,
            device,
            args,
        )

        scheduler.step(float(val_metrics["loss"]))
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}; no validation improvement for {args.patience} epochs.")
            break

    if best_state_dict is None or best_val_metrics is None:
        raise RuntimeError("Training finished without a validation-selected checkpoint.")

    model.load_state_dict(best_state_dict)
    metrics_by_split = {
        "train": _evaluate(model, train_eval_loader, criterion, device),
        "val": _evaluate(model, val_loader, criterion, device),
    }
    print("Evaluating test exactly once after reloading best validation checkpoint...")
    metrics_by_split["test"] = _evaluate(model, test_loader, criterion, device)

    predictions_by_split = {
        "train": _prediction_frame(data.metadata_train, metrics_by_split["train"], "train"),
        "val": _prediction_frame(data.metadata_val, metrics_by_split["val"], "val"),
        "test": _prediction_frame(data.metadata_test, metrics_by_split["test"], "test"),
    }
    run_config["best_epoch"] = int(best_epoch)
    run_config["best_validation_rank"] = list(best_rank or [])
    run_config["best_validation_metrics"] = best_val_metrics
    run_config["epochs_ran"] = int(len(history))
    run_config["final_metrics"] = {
        split: _metric_subset(metrics)
        for split, metrics in metrics_by_split.items()
    }

    _log_tensorboard_final(writer, metrics_by_split, int(best_epoch))
    if writer is not None:
        writer.flush()
        writer.close()

    _save_outputs(output_dir, run_config, history, metrics_by_split, predictions_by_split, data, best_state_dict)
    test_metrics = run_config["final_metrics"]["test"]
    print(f"Best epoch: {best_epoch}")
    print(
        "Test metrics: "
        f"mcc={test_metrics['mcc']:.4f}, f1={test_metrics['f1']:.4f}, "
        f"pr_auc={test_metrics['pr_auc']}, roc_auc={test_metrics['roc_auc']}"
    )
    print(f"Outputs saved in: {output_dir}")
    return output_dir


def _print_contract(args: argparse.Namespace, params: dict[str, Any] | None, validation: dict[str, Any]) -> None:
    print("Grouped DenseNet augmentation final training contract")
    print(f"Strategy: {args.strategy}")
    print(f"Manifest: {args.manifest}")
    print("Model: DenseNet121Optuna, unfreeze_blocks=0, apply_clahe=False")
    print(f"Split counts: {validation['split_counts']}")
    print(f"Class counts: {validation['class_counts']}")
    print(f"Crossed groups: {len(validation['crossed_groups'])}")
    print(f"Test-crossed groups: {len(validation['test_crossed_groups'])}")
    print("Augmentation scope: train only; val/test clean")
    print("Scheduler: ReduceLROnPlateau on val_loss")
    print(f"Checkpoint/early stopping: validation only ({args.selection_mode})")
    print("Test usage: one final evaluation after best validation checkpoint")
    print(f"TensorBoard: {args.tensorboard_log} | histogram_every={args.histogram_every} | activation_batches={args.activation_histogram_batches}")
    if params is None:
        print("Params: MISSING for real training")
    else:
        print(f"Params source: {params['params_source']}")
        print(
            "Params: "
            f"dropout={params['dropout_rate']}, lr={params['learning_rate']}, "
            f"batch_size={params['batch_size']}, weight_decay={params['weight_decay']}, "
            f"loss={params['loss']}, sampler={params['weighted_sampler_effective']}"
        )


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if args.patience < 1:
        parser.error("--patience must be at least 1.")
    if args.lr_patience < 1:
        parser.error("--lr-patience must be at least 1.")
    if args.params_json and args.use_known_optuna_params:
        parser.error("Use --params-json or --use-known-optuna-params, not both.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.histogram_every < 0:
        parser.error("--histogram-every must be >= 0; use 0 to disable histograms.")
    if args.activation_histogram_batches < 0:
        parser.error("--activation-histogram-batches must be >= 0.")
    if args.smoke:
        args.epochs = min(args.epochs, args.smoke_epochs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    parser.add_argument("--params-json", default=None, help="Path to grouped Colab best_params.json or inline JSON.")
    parser.add_argument("--params-root", default=None, help="Directory containing per-strategy grouped best_params files.")
    parser.add_argument("--use-known-optuna-params", action="store_true", help="Use embedded known params where available.")
    parser.add_argument("--known-optuna-root", default=str(DEFAULT_KNOWN_OPTUNA_ROOT))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--run-name", default=None, help="Exact output folder name under --output-root.")
    parser.add_argument("--tag", default="final")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--lr-patience", type=int, default=8)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--batch-size", type=int, default=None, help="Override Optuna batch_size only for memory emergencies.")
    parser.add_argument("--target-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-mode", choices=("val_rank", "val_loss"), default="val_rank")
    parser.add_argument("--tensorboard-log", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--histogram-every", type=int, default=1, help="Write TensorBoard histograms every N epochs; 0 disables histograms.")
    parser.add_argument("--activation-histogram-batches", type=int, default=1, help="Batches per split sampled for denseblock4 activation histograms.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Tiny functional run; not a scientific result.")
    parser.add_argument("--smoke-epochs", type=int, default=2)
    parser.add_argument("--smoke-max-train", type=int, default=12)
    parser.add_argument("--smoke-max-val", type=int, default=6)
    parser.add_argument("--smoke-max-test", type=int, default=6)
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    args.manifest = str(Path(args.manifest))
    args.output_root = str(Path(args.output_root))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest, validation = _validate_manifest(Path(args.manifest))
    params = _resolve_params(args, allow_missing=args.dry_run)
    _print_contract(args, params, validation)
    if args.dry_run:
        print("Dry run only. No arrays loaded, no training, no test evaluation.")
        return 0
    if params is None:
        raise MissingParamsError("Real training requires params.")
    _run_training(args, params, manifest, validation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
