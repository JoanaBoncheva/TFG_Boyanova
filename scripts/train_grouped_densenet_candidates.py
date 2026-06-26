"""Dry-run-first training entrypoint for grouped-split DenseNet candidates."""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.grouped_manifest_loader import (  # noqa: E402
    load_arrays_from_manifest,
    load_grouped_manifest,
    split_arrays_by_manifest,
)
from parteclasica.grouped_splits import validate_group_split  # noqa: E402


MODEL_CONFIGS = {
    "densenet0": {
        "label": "0blk Optuna refiltrado",
        "apply_clahe": False,
        "unfreeze_blocks": 0,
        "dropout_rate": 0.4979,
        "optimizer": "AdamW",
        "lr": 5e-4,
        "weight_decay": 0.0013,
        "loss": "FocalLoss(alpha=0.7, gamma=3.5)",
        "focal_alpha": 0.7,
        "focal_gamma": 3.5,
        "batch_size": 16,
        "selection_metric": "val_f1",
    },
    "clahe_densenet0": {
        "label": "CLAHE + 0blk Optuna refiltrado",
        "apply_clahe": True,
        "unfreeze_blocks": 0,
        "dropout_rate": 0.4979,
        "optimizer": "AdamW",
        "lr": 5e-4,
        "weight_decay": 0.0013,
        "loss": "FocalLoss(alpha=0.7, gamma=3.5)",
        "focal_alpha": 0.7,
        "focal_gamma": 3.5,
        "batch_size": 16,
        "selection_metric": "val_f1",
    },
}


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _safe_tag(tag: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag.strip())
    return cleaned or "run"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def _apply_clahe_image(
    image_array: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply the same LAB-channel CLAHE policy used in ``parteclasica.utils``."""
    is_float = image_array.dtype.kind == "f"
    if is_float:
        img_uint8 = (image_array * 255).clip(0, 255).astype(np.uint8)
    else:
        img_uint8 = image_array.astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if img_uint8.ndim == 2:
        output_uint8 = clahe.apply(img_uint8)
    elif img_uint8.ndim == 3 and img_uint8.shape[2] == 3:
        img_lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(img_lab)
        l_eq = clahe.apply(l_channel)
        img_lab_eq = cv2.merge((l_eq, a_channel, b_channel))
        output_uint8 = cv2.cvtColor(img_lab_eq, cv2.COLOR_LAB2RGB)
    else:
        return image_array

    if is_float:
        return output_uint8.astype(np.float32) / 255.0
    return output_uint8


def _apply_clahe_batch(X: np.ndarray) -> np.ndarray:
    return np.stack([_apply_clahe_image(img) for img in X]).astype(np.float32)


def _to_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    *,
    weighted_sampler: bool,
    shuffle: bool,
    num_workers: int,
):
    import torch
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

    X_tensor = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2)
    y_tensor = torch.tensor(y.astype(int), dtype=torch.long)
    dataset = TensorDataset(X_tensor, y_tensor)

    sampler = None
    if weighted_sampler:
        counts = np.bincount(y.astype(int), minlength=2)
        weights = np.zeros_like(counts, dtype=np.float64)
        nonzero = counts > 0
        weights[nonzero] = 1.0 / counts[nonzero]
        sample_weights = weights[y.astype(int)]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prob_class_1: np.ndarray | None,
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    if prob_class_1 is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, prob_class_1))
        metrics["pr_auc"] = float(average_precision_score(y_true, prob_class_1))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def _evaluate(model, loader, criterion, device) -> dict[str, Any]:
    import torch

    model.eval()
    total_loss = 0.0
    total_items = 0
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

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
            all_labels.append(labels.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

    y_true = np.concatenate(all_labels)
    probs = np.concatenate(all_probs)
    y_pred = probs.argmax(axis=1)
    metrics = _compute_binary_metrics(y_true, y_pred, probs[:, 1])
    metrics["loss"] = float(total_loss / total_items) if total_items else 0.0
    metrics["y_true"] = y_true
    metrics["y_pred"] = y_pred
    metrics["probs"] = probs
    return metrics


def _train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    import torch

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


def _create_model(config: dict[str, Any], device):
    from parteclasica.models import DenseNet121Optuna

    model = DenseNet121Optuna(
        num_classes=2,
        dropout_rate=float(config["dropout_rate"]),
        unfreeze_blocks=int(config["unfreeze_blocks"]),
    )
    return model.to(device)


def _write_run_readme(output_dir: Path, config: dict[str, Any], metrics_test: dict[str, Any]) -> None:
    lines = [
        "# Grouped split DenseNet run",
        "",
        f"Model key: `{config['model_key']}`",
        f"Model label: `{config['model_label']}`",
        f"Tag: `{config['tag']}`",
        f"Created at: {config['created_at']}",
        "",
        "This run uses the grouped manifest and does not recreate splits.",
        "Historic notebooks and Optuna results were not modified.",
        "",
        "## Selection",
        "",
        f"Best epoch: {config['best_epoch']}",
        f"Best validation F1: {config['best_val_f1']:.6f}",
        "",
        "## Test metrics",
        "",
        f"- Accuracy: {metrics_test['accuracy']:.6f}",
        f"- Precision: {metrics_test['precision']:.6f}",
        f"- Sensitivity: {metrics_test['sensitivity']:.6f}",
        f"- Specificity: {metrics_test['specificity']:.6f}",
        f"- F1: {metrics_test['f1']:.6f}",
        f"- MCC: {metrics_test['mcc']:.6f}",
        f"- ROC-AUC: {metrics_test['roc_auc']}",
        f"- PR-AUC: {metrics_test['pr_auc']}",
        "",
        "Smoke runs are functional checks only, not scientific results.",
    ]
    output_dir.joinpath("README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _save_outputs(
    output_dir: Path,
    run_config: dict[str, Any],
    history: list[dict[str, Any]],
    val_last: dict[str, Any],
    test_metrics: dict[str, Any],
    metadata_test: pd.DataFrame,
) -> None:
    import torch

    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "history.csv", index=False)

    serializable_val = {k: v for k, v in val_last.items() if k not in {"y_true", "y_pred", "probs"}}
    serializable_test = {k: v for k, v in test_metrics.items() if k not in {"y_true", "y_pred", "probs"}}

    (output_dir / "metrics_val_last.json").write_text(
        json.dumps(serializable_val, indent=2, default=_json_default),
        encoding="utf-8",
    )
    (output_dir / "metrics_test.json").write_text(
        json.dumps(serializable_test, indent=2, default=_json_default),
        encoding="utf-8",
    )
    cm = np.array(
        [
            [test_metrics["tn"], test_metrics["fp"]],
            [test_metrics["fn"], test_metrics["tp"]],
        ],
        dtype=int,
    )
    pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(
        output_dir / "confusion_matrix_test.csv"
    )

    predictions = metadata_test.copy()
    probs = test_metrics["probs"]
    predictions["pred"] = test_metrics["y_pred"].astype(int)
    predictions["prob_class_0"] = probs[:, 0]
    predictions["prob_class_1"] = probs[:, 1]
    predictions["correct"] = predictions["label"].astype(int).to_numpy() == predictions["pred"].to_numpy()
    prediction_columns = [
        "ref",
        "filename",
        "img_path",
        "stage",
        "label",
        "group_id",
        "split",
        "pred",
        "prob_class_0",
        "prob_class_1",
        "correct",
    ]
    existing_columns = [column for column in prediction_columns if column in predictions.columns]
    predictions.loc[:, existing_columns].to_csv(output_dir / "predictions_test.csv", index=False)

    torch.save(run_config["best_state_dict"], output_dir / "model_state.pt")
    clean_config = dict(run_config)
    clean_config.pop("best_state_dict", None)
    (output_dir / "config.json").write_text(
        json.dumps(clean_config, indent=2, default=_json_default),
        encoding="utf-8",
    )
    _write_run_readme(output_dir, clean_config, serializable_test)


def _prepare_data(manifest_path: Path, target_size: int, apply_clahe: bool) -> tuple[dict[str, object], pd.DataFrame]:
    manifest = load_grouped_manifest(manifest_path)
    X, y, metadata = load_arrays_from_manifest(manifest, target_size=target_size)
    if apply_clahe:
        X = _apply_clahe_batch(X)
    splits = split_arrays_by_manifest(X, y, metadata)
    return splits, manifest


def _run_training(args: argparse.Namespace, config: dict[str, Any], validation: dict[str, Any]) -> Path:
    import torch
    from parteclasica.models import FocalLoss

    _set_seed(args.seed)
    batch_size = args.batch_size or int(config["batch_size"])
    manifest_path = Path(args.manifest)
    created_at = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    run_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.model}_{_safe_tag(args.tag)}"
    output_root = Path(args.output_root)
    output_dir = output_root / run_name
    output_dir.mkdir(parents=True, exist_ok=False)

    print("Loading grouped manifest arrays...")
    splits, manifest = _prepare_data(manifest_path, args.target_size, bool(config["apply_clahe"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders = {
        "train": _to_loader(
            splits["X_train"],
            splits["y_train"],
            batch_size,
            weighted_sampler=True,
            shuffle=True,
            num_workers=args.num_workers,
        ),
        "val": _to_loader(
            splits["X_val"],
            splits["y_val"],
            batch_size,
            weighted_sampler=False,
            shuffle=False,
            num_workers=args.num_workers,
        ),
        "test": _to_loader(
            splits["X_test"],
            splits["y_test"],
            batch_size,
            weighted_sampler=False,
            shuffle=False,
            num_workers=args.num_workers,
        ),
    }
    metadata_test = splits["metadata_test"]

    model = _create_model(config, device)
    criterion = FocalLoss(alpha=float(config["focal_alpha"]), gamma=float(config["focal_gamma"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )

    run_config: dict[str, Any] = {
        "created_at": created_at,
        "model_key": args.model,
        "model_label": config["label"],
        "tag": args.tag,
        "manifest": str(manifest_path),
        "output_dir": str(output_dir),
        "target_size": args.target_size,
        "epochs": args.epochs,
        "batch_size": batch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "device": str(device),
        "n_images": int(len(manifest)),
        "split_counts": validation["split_counts"],
        "class_counts": validation["class_counts"],
        "group_counts": validation["group_counts"],
        "crossed_groups": len(validation["crossed_groups"]),
        "test_crossed_groups": len(validation["test_crossed_groups"]),
        "model_config": config,
        "augmentation": "none",
        "clahe_applied_in_memory": bool(config["apply_clahe"]),
        "selection_metric": config["selection_metric"],
    }

    print(f"Training on device: {device}")
    print(f"Output dir: {output_dir}")
    print("No augmentation is added in this phase; weighted sampler is train-only.")

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    best_state_dict = None
    last_val_metrics: dict[str, Any] | None = None

    for epoch in range(1, args.epochs + 1):
        train_loss = _train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_metrics = _evaluate(model, loaders["val"], criterion, device)
        last_val_metrics = val_metrics
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_sensitivity": val_metrics["sensitivity"],
            "val_specificity": val_metrics["specificity"],
            "val_mcc": val_metrics["mcc"],
        }
        history.append(row)
        print(
            "Epoch "
            f"{epoch}/{args.epochs} - train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_mcc={val_metrics['mcc']:.4f}"
        )

        if float(val_metrics["f1"]) > best_val_f1:
            best_val_f1 = float(val_metrics["f1"])
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

    if best_state_dict is None or last_val_metrics is None:
        raise RuntimeError("Training finished without producing a validation state.")

    model.load_state_dict(best_state_dict)
    test_metrics = _evaluate(model, loaders["test"], criterion, device)
    run_config["best_epoch"] = best_epoch
    run_config["best_val_f1"] = best_val_f1
    run_config["best_state_dict"] = best_state_dict

    _save_outputs(output_dir, run_config, history, last_val_metrics, test_metrics, metadata_test)
    print(f"Best epoch: {best_epoch} (val_f1={best_val_f1:.4f})")
    print(
        "Test metrics: "
        f"accuracy={test_metrics['accuracy']:.4f}, f1={test_metrics['f1']:.4f}, "
        f"sensitivity={test_metrics['sensitivity']:.4f}, "
        f"specificity={test_metrics['specificity']:.4f}, mcc={test_metrics['mcc']:.4f}"
    )
    return output_dir


def _print_contract(args: argparse.Namespace, config: dict[str, Any], validation: dict[str, Any]) -> None:
    batch_size = args.batch_size or int(config["batch_size"])
    output_root = Path(args.output_root)
    print("Grouped DenseNet training entrypoint")
    print(f"Model key: {args.model}")
    print(f"Model label: {config['label']}")
    print(f"Manifest: {args.manifest}")
    print(f"Target size: {args.target_size}")
    print(f"Epochs requested: {args.epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Output root: {output_root}")
    print(f"Tag: {args.tag}")
    print(f"Split counts: {validation['split_counts']}")
    print(f"Class counts: {validation['class_counts']}")
    print(f"Group counts: {validation['group_counts']}")
    print(f"Crossed groups: {len(validation['crossed_groups'])}")
    print(f"Test-crossed groups: {len(validation['test_crossed_groups'])}")
    print("Hyperparameters:")
    for key in ("unfreeze_blocks", "dropout_rate", "optimizer", "lr", "weight_decay", "loss", "apply_clahe"):
        print(f"  {key}: {config[key]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="densenet0")
    parser.add_argument(
        "--manifest",
        default=str(REPO_ROOT / "data_splits" / "grouped_split_20260523_161200.csv"),
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--target-size", type=int, default=128)
    parser.add_argument("--dry-run", action="store_true", help="Print the audited contract without training.")
    parser.add_argument("--run-training", action="store_true", help="Explicitly enable real training.")
    parser.add_argument("--tag", default="run", help="Run label used in the output folder name.")
    parser.add_argument("--output-root", default=str(REPO_ROOT / "results_grouped_split"))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if args.dry_run and args.run_training:
        parser.error("Use either --dry-run or --run-training, not both.")

    config = dict(MODEL_CONFIGS[args.model])
    manifest = load_grouped_manifest(args.manifest)
    validation_df = manifest.copy()
    validation_df["matched"] = True
    validation = validate_group_split(validation_df, "split")
    if validation["has_group_leakage"]:
        raise RuntimeError("Grouped manifest validation found crossed groups.")

    _print_contract(args, config, validation)

    if not args.run_training:
        print("Dry run only. Pass --run-training in a later, explicit step to train.")
        return 0

    output_dir = _run_training(args, config, validation)
    print(f"Training completed. Outputs saved in: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
