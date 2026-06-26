"""Train the chosen classical baseline CNN on grouped RGB pickle files.

Chosen baseline: ``KFoldBaselineV2CNN`` from ``baseline_model.ipynb`` because it
was the most balanced simple classical CNN in that notebook (test F1 around
0.615, MCC around 0.34, ROC-AUC around 0.70) without adding CLAHE or offline
augmentation as another variable.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from parteclasica.models import FocalLoss, KFoldBaselineV2CNN  # noqa: E402


DEFAULT_RGB_ROOT = REPO_ROOT / "cuantica" / "grouped_rgb_pkl_128"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "results_grouped_classic_baseline_cnn"
SPLITS = ("train", "val", "test")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-root", type=Path, default=DEFAULT_RGB_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tag", default="")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1.08e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--focal-alpha", type=float, default=0.6)
    parser.add_argument("--focal-gamma", type=float, default=3.5)
    parser.add_argument("--patience", type=int, default=16)
    parser.add_argument("--lr-patience", type=int, default=5)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260604)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--smoke-limit-per-split", type=int, default=8)
    parser.add_argument("--allow-training", action="store_true")
    parser.add_argument("--eval-test-final", action="store_true")
    return parser.parse_args(argv)


def safe_tag(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("_")


def output_dir_for(args: argparse.Namespace) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = safe_tag(args.tag) if args.tag else "run"
    return args.output_root / f"{stamp}_kfold_baseline_v2_{tag}"


def write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    def default(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return None if not np.isfinite(float(value)) else float(value)
        if isinstance(value, float):
            return None if not np.isfinite(value) else value
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=default) + "\n", encoding="utf-8")


def set_seed(seed: int, cuda: bool) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def resolve_device(value: str):
    import torch
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def load_split(rgb_root: Path, split: str, limit: int = 0) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    split_dir = rgb_root / split
    images = np.asarray(load_pickle(split_dir / f"{split}_imgs.pkl"), dtype=np.float32)
    labels = np.asarray(load_pickle(split_dir / f"{split}_labels.pkl"), dtype=np.int64)
    manifest_path = split_dir / f"{split}_manifest.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame({"label": labels})
    if limit > 0:
        images = images[:limit]
        labels = labels[:limit]
        manifest = manifest.head(limit).copy()
    return images, labels, manifest.reset_index(drop=True)


class RGBPklDataset:
    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        self.images = images
        self.labels = labels
    def __len__(self) -> int:
        return len(self.labels)
    def __getitem__(self, index: int):
        import torch
        image = np.transpose(self.images[index], (2, 0, 1)).astype(np.float32)
        return torch.from_numpy(image), torch.tensor(int(self.labels[index]), dtype=torch.long)


def make_loader(images: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool, num_workers: int):
    from torch.utils.data import DataLoader
    return DataLoader(RGBPklDataset(images, labels), batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=False)


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, pred, labels=[0, 1]).ravel()]
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
        out["pr_auc"] = float(average_precision_score(y_true, prob))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    out["pred"] = pred
    return out


def evaluate(model, loader, criterion, device, threshold: float) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    model.eval()
    losses, probs, labels_all, logits_all = [], [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses.append(float(criterion(logits, y).item()))
            p = F.softmax(logits, dim=1).detach().cpu().numpy()
            probs.append(p[:, 1])
            labels_all.append(y.detach().cpu().numpy())
            logits_all.append(logits.detach().cpu().numpy())
    y_true = np.concatenate(labels_all).astype(int)
    prob = np.concatenate(probs).astype(float)
    logits = np.concatenate(logits_all)
    out = compute_metrics(y_true, prob, threshold)
    out["loss"] = float(np.mean(losses))
    out["prob_class_1"] = prob
    out["prob_class_0"] = 1.0 - prob
    out["logits"] = logits
    return out


def train_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def predictions_frame(meta: pd.DataFrame, split: str, metrics: dict[str, Any]) -> pd.DataFrame:
    out = meta.copy().reset_index(drop=True)
    out["split_eval"] = split
    out["model_key"] = "classic_kfold_baseline_v2"
    out["pred"] = metrics["pred"].astype(int)
    out["prob_class_0"] = metrics["prob_class_0"]
    out["prob_class_1"] = metrics["prob_class_1"]
    out["correct"] = out["label"].astype(int).to_numpy() == out["pred"].to_numpy()
    out["confidence"] = out[["prob_class_0", "prob_class_1"]].max(axis=1)
    return out


def main(argv: list[str] | None = None) -> int:
    import torch
    args = parse_args(argv)
    device = resolve_device(args.device)
    set_seed(args.seed, cuda=device.type == "cuda")
    output_dir = output_dir_for(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    limit = args.smoke_limit_per_split if args.smoke else 0
    data = {split: load_split(args.rgb_root, split, limit) for split in SPLITS}
    if not args.smoke and not args.allow_training:
        raise SystemExit("Pass --allow-training for non-smoke training.")

    config = vars(args).copy()
    config.update({"output_dir": str(output_dir), "chosen_baseline": "KFoldBaselineV2CNN", "test_usage": "reserved unless --eval-test-final"})
    write_json(output_dir / "config.json", config)

    loaders = {split: make_loader(data[split][0], data[split][1], args.batch_size, split == "train", args.num_workers) for split in SPLITS}
    model = KFoldBaselineV2CNN(num_classes=2).to(device)
    criterion = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=args.lr_patience, factor=args.lr_factor, min_lr=args.min_lr)

    epochs = args.smoke_epochs if args.smoke else args.epochs
    history, best_f1, best_epoch, stale = [], -1.0, 0, 0
    for epoch in range(1, epochs + 1):
        train_loss_optim = train_epoch(model, loaders["train"], criterion, optimizer, device)
        train_m = evaluate(model, loaders["train"], criterion, device, args.threshold)
        val_m = evaluate(model, loaders["val"], criterion, device, args.threshold)
        scheduler.step(val_m["f1"])
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss_optim": train_loss_optim}
        for prefix, metrics in [("train", train_m), ("val", val_m)]:
            for key in ["loss", "accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc", "pr_auc"]:
                row[f"{prefix}_{key}"] = metrics.get(key)
        history.append(row)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        if val_m["f1"] > best_f1 + 1e-9:
            best_f1, best_epoch, stale = float(val_m["f1"]), epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "best_val_f1": best_f1, "config": config}, output_dir / "checkpoint_best_val.pt")
        else:
            stale += 1
        print(f"epoch={epoch:03d} train_loss={train_m['loss']:.4f} val_f1={val_m['f1']:.4f} best_epoch={best_epoch}", flush=True)
        if stale >= args.patience:
            break

    best = torch.load(output_dir / "checkpoint_best_val.pt", map_location=device)
    model.load_state_dict(best["model_state_dict"])
    eval_splits = ["train", "val"] + (["test"] if args.eval_test_final else [])
    metrics_by_split = {split: evaluate(model, loaders[split], criterion, device, args.threshold) for split in eval_splits}
    metric_rows = []
    pred_frames = []
    for split in eval_splits:
        row = {"split": split}
        row.update({k: v for k, v in metrics_by_split[split].items() if k not in {"pred", "prob_class_0", "prob_class_1", "logits"}})
        metric_rows.append(row)
        pred = predictions_frame(data[split][2], split, metrics_by_split[split])
        pred.to_csv(output_dir / f"predictions_{split}.csv", index=False)
        pred_frames.append(pred)
    pd.DataFrame(metric_rows).to_csv(output_dir / "metrics_train_val_test.csv", index=False)
    pd.concat(pred_frames, ignore_index=True, sort=False).to_csv(output_dir / "predictions_all_splits.csv", index=False)
    with (output_dir / "outputs_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["artifact", "description", "selection_role"])
        writer.writerow(["checkpoint_best_val.pt", "checkpoint selected by validation F1", "validation_only"])
        writer.writerow(["metrics_train_val_test.csv", "metrics; test only if enabled", "final_test_once_if_enabled"])
        writer.writerow(["predictions_all_splits.csv", "predictions from best validation checkpoint", "final_test_once_if_enabled"])
    write_json(output_dir / "run_summary.json", {"best_epoch": int(best["epoch"]), "best_val_f1": float(best["best_val_f1"]), "metrics": metric_rows, "eval_splits": eval_splits})
    print(f"Run written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
