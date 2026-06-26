"""
densenet_clahe_classic_optimizer.py
-------------------------------------
Optuna hyperparameter optimizer for DenseNet121 using:
  - CLAHE preprocessing applied to all images before splitting.
  - Offline classical augmentations (flip + rot10, CLAHE-compatible only)
    loaded from disk and added to training folds only.

Usage:
    # Step 1: generate CLAHE-preprocessed augmented images (once)
    python optuna_pipeline/generate_augmented_clahe_data.py

    # Step 2: run optimization
    python optuna_pipeline/densenet_clahe_classic_optimizer.py \
           --trials 30 --epochs 60 --workers 4
"""

import os
import sys
import csv
import torch
import numpy as np
import optuna
import cv2

# Prevent OpenCV from causing deadlocks in PyTorch DataLoader workers (mostly on Linux)
cv2.setNumThreads(0)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from torch.utils.data import DataLoader, WeightedRandomSampler
from optuna.pruners import MedianPruner
from parteclasica.utils import load_classic_data, CustomImageDataset, apply_clahe
from parteclasica.models import FocalLoss, DenseNet121Optuna
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from optuna_pipeline.utils.optuna_utils import (
    create_experiment_directory,
    save_study_results,
    generate_visualizations,
)

# ---------------------------------------------------------------------------
# Manifest helpers (reused from classic_aug_optimizer.py)
# ---------------------------------------------------------------------------

def load_manifest(manifest_path: str) -> dict:
    """
    Load augmented_ims_clahe/manifest.csv and return a dict:
        { orig_idx (int): list of (aug_type, file_path, label) }
    """
    mapping = {}
    with open(manifest_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx   = int(row['orig_idx'])
            entry = (row['aug_type'], row['file_path'], int(row['label']))
            mapping.setdefault(idx, []).append(entry)
    return mapping


def load_augmented_for_indices(aug_map: dict, train_indices):
    """
    For a set of training fold indices, load all augmented variants from disk.
    Returns (X_aug, y_aug) as numpy arrays.
    """
    X_aug_list, y_aug_list = [], []
    for idx in train_indices:
        if idx in aug_map:
            for _, fpath, label in aug_map[idx]:
                X_aug_list.append(np.load(fpath))
                y_aug_list.append(label)
    if X_aug_list:
        return (np.array(X_aug_list, dtype=np.float32),
                np.array(y_aug_list, dtype=np.int64))
    return (np.empty((0, 128, 128, 3), dtype=np.float32),
            np.empty((0,), dtype=np.int64))

# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def objective(trial, X_dev, y_dev, aug_map, device, experiment_config={}):
    """
    Optuna objective with Stratified K-Fold CV.
    Training folds: CLAHE originals + offline augmented variants.
    Validation folds: CLAHE originals only.
    """
    # --- Hyperparameters ---
    unfreeze_layers = trial.suggest_int('unfreeze_layers', 0, 2)
    dropout_rate    = trial.suggest_float('dropout', 0.1, 0.7)

    lr             = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
    batch_size     = trial.suggest_categorical('batch_size', [8, 16, 32])
    
    # Optimizer is fixed to AdamW
    weight_decay   = trial.suggest_float('weight_decay', 1e-6, 1e-1, log=True)

    focal_gamma = trial.suggest_float('focal_gamma', 0.5, 5.0, step=0.5)
    focal_alpha = trial.suggest_float('focal_alpha', 0.1, 0.9, step=0.1)

    torch.manual_seed(42)
    np.random.seed(42)

    # --- Single Validation Split (80/20) for faster Optuna Search ---
    n_splits    = 1
    sss         = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.20, random_state=42)
    fold_scores = []
    num_workers = experiment_config.get('num_workers', 2)
    max_epochs  = experiment_config.get('max_epochs', 100)

    for fold, (train_idx, val_idx) in enumerate(sss.split(X_dev, y_dev)):

        # Training: CLAHE originals + offline augmented variants
        X_train_orig = X_dev[train_idx]
        y_train_orig = y_dev[train_idx]

        X_aug, y_aug = load_augmented_for_indices(aug_map, train_idx)

        if len(X_aug) > 0:
            X_train = np.concatenate([X_train_orig, X_aug], axis=0)
            y_train = np.concatenate([y_train_orig, y_aug], axis=0)
        else:
            X_train = X_train_orig
            y_train = y_train_orig

        # Validation: CLAHE originals only
        X_val = X_dev[val_idx]
        y_val = y_dev[val_idx]

        # Class-balanced sampler on the combined training set
        class_counts   = np.bincount(y_train)
        class_weights  = np.where(class_counts > 0, 1.0 / class_counts, 0.0)
        sample_weights = class_weights[y_train]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

        train_dataset = CustomImageDataset(X_train, y_train, transform=None)
        val_dataset   = CustomImageDataset(X_val,   y_val,   transform=None)

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=sampler, shuffle=False,
            num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
        )

        # Fresh model per fold
        model     = DenseNet121Optuna(num_classes=2, dropout_rate=dropout_rate,
                                      unfreeze_blocks=unfreeze_layers).to(device)
        criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

        # Fixed AdamW execution
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=5, factor=0.5
        )

        best_fold_f1 = 0.0
        patience     = 8
        patience_ctr = 0

        for epoch in range(max_epochs):
            model.train()
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                criterion(model(images), labels).backward()
                optimizer.step()

            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    _, preds = torch.max(model(images), 1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

            val_f1 = f1_score(all_labels, all_preds, zero_division=0)

            if val_f1 > best_fold_f1:
                best_fold_f1 = val_f1
                patience_ctr = 0
            else:
                patience_ctr += 1

            # Provide visibility into the slow training process
            print(f"Trial {trial.number} | Fold {fold+1}/{n_splits} | Epoch {epoch+1}/{max_epochs} | Val F1: {val_f1:.4f} (Best: {best_fold_f1:.4f})")

            if patience_ctr >= patience:
                print(f"Early stopping triggered at epoch {epoch+1} for Fold {fold+1}.")
                break

            scheduler.step(val_f1)

        fold_scores.append(best_fold_f1)

    return float(np.mean(fold_scores))

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run_optimization(n_trials=20, n_jobs=1, num_workers=2, max_epochs=100,
                     aug_dir='augmented_ims_clahe', clahe_clip=2.0):

    EXPERIMENT_NAME = 'densenet_clahe_classic'
    print(f'--- Optuna Experiment: {EXPERIMENT_NAME} ---')
    print(f'Trials={n_trials}  Jobs={n_jobs}  Workers={num_workers}  '
          f'Epochs={max_epochs}  Aug dir={aug_dir}')

    IMG_DIR    = 'parteclasica/classicdata_RGB'
    EXCEL_PATH = '../../Datos/Casos_cancer_red_241104_anon.xlsx'
    if not os.path.exists(EXCEL_PATH):
        EXCEL_PATH = (
            '/Users/user/Documents/Joana/UNI/2025-2026/'
            'proj/qcnn/Datos/Casos_cancer_red_241104_anon.xlsx'
        )

    # Check augmented data exists
    manifest_path = os.path.join(aug_dir, 'manifest.csv')
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f'Manifest not found at {manifest_path}. '
            'Run generate_augmented_clahe_data.py first.'
        )

    # 1. Load raw data and apply CLAHE
    print('Loading dataset...')
    X_raw, y, _ = load_classic_data(IMG_DIR, EXCEL_PATH, target_size=128)
    print(f'Applying CLAHE (clip_limit={clahe_clip}) to {len(X_raw)} images...')
    X = np.array([apply_clahe(img, clip_limit=clahe_clip) for img in X_raw], dtype=np.float32)
    print('CLAHE complete.')

    # 2. Outer test split — same seed as generator (critical for consistency)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    for dev_idx, test_idx in sss.split(X, y):
        X_dev, X_test = X[dev_idx], X[test_idx]
        y_dev, y_test = y[dev_idx], y[test_idx]

    print(f'Dev (for CV)={X_dev.shape}  Test (hold-out)={X_test.shape}')

    # 3. Load augmented manifest
    aug_map = load_manifest(manifest_path)
    print(f'Manifest loaded: {sum(len(v) for v in aug_map.values())} variants.')

    experiment_config = {'num_workers': num_workers, 'max_epochs': max_epochs}

    # 4. Pre-download DenseNet weights to avoid multiprocessing lock
    print('Pre-downloading DenseNet121 weights...')
    from torchvision.models import densenet121, DenseNet121_Weights
    _ = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    print('Pre-download complete.')

    # 5. Optuna study
    experiment_dir = create_experiment_directory(EXPERIMENT_NAME)
    db_path = f'sqlite:///{experiment_dir}/optuna_study.db'

    storage = optuna.storages.RDBStorage(url=db_path)
    study = optuna.create_study(
        study_name=EXPERIMENT_NAME,
        direction='maximize',
        storage=storage,
        load_if_exists=True,
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Optimizing on {device}...')

    study.optimize(
        lambda trial: objective(trial, X_dev, y_dev, aug_map, device, experiment_config),
        n_trials=n_trials,
        n_jobs=n_jobs,
        show_progress_bar=True,
    )

    print('Saving results...')
    save_study_results(study, experiment_dir)
    generate_visualizations(study, experiment_dir)

    print(f'Experiment complete! Results in: {experiment_dir}')
    print(f'Best CV F1 : {study.best_value:.4f}')
    print(f'Best Params: {study.best_params}')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--trials',     type=int,   default=20)
    parser.add_argument('--jobs',       type=int,   default=1)
    parser.add_argument('--workers',    type=int,   default=2)
    parser.add_argument('--epochs',     type=int,   default=100)
    parser.add_argument('--aug_dir',    default='augmented_ims_clahe')
    parser.add_argument('--clahe_clip', type=float, default=2.0)
    args = parser.parse_args()

    run_optimization(
        n_trials=args.trials,
        n_jobs=args.jobs,
        num_workers=args.workers,
        max_epochs=args.epochs,
        aug_dir=args.aug_dir,
        clahe_clip=args.clahe_clip,
    )
