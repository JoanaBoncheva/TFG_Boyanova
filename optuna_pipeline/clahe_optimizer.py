"""
clahe_optimizer.py
------------------
Optuna hyperparameter optimizer (K-Fold CV) on CLAHE-preprocessed images.

Apply CLAHE to all images ONCE before optimization begins, then run the
same K-Fold search as optimizer_kfold.py on the enhanced data.

Usage:
    python optuna_pipeline/clahe_optimizer.py --trials 20 --workers 2
"""

import os
import sys
import torch
import numpy as np
import optuna

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from torch.utils.data import DataLoader, WeightedRandomSampler
from optuna.pruners import MedianPruner
from parteclasica.utils import load_classic_data, CustomImageDataset, apply_clahe
from parteclasica.models import FocalLoss
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from optuna_pipeline.utils.cnn_builder import OptunaCNN
from optuna_pipeline.utils.optuna_utils import (
    create_experiment_directory,
    save_study_results,
    generate_visualizations,
)

# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def objective(trial, X_dev, y_dev, device, experiment_config={}):
    """
    Optuna objective using Stratified K-Fold CV on CLAHE-preprocessed data.
    Identical structure to optimizer_kfold.py — only the input data differs.
    """
    # --- Hyperparameters ---
    lr            = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
    batch_size    = trial.suggest_categorical('batch_size', [8, 16, 32])
    optimizer_name = trial.suggest_categorical('optimizer', ['Adam', 'AdamW', 'SGD'])

    # Weight decay only meaningful for AdamW
    if optimizer_name == 'AdamW':
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-1, log=True)
    else:
        weight_decay = 0.0

    focal_gamma    = trial.suggest_float('focal_gamma', 0.5, 5.0, step=0.5)
    focal_alpha    = trial.suggest_float('focal_alpha', 0.1, 0.9, step=0.1)
    scheduler_name = trial.suggest_categorical('scheduler', ['ReduceLROnPlateau', 'CosineAnnealing', 'None'])

    torch.manual_seed(42)
    np.random.seed(42)

    # --- K-Fold ---
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_scores = []
    num_workers = experiment_config.get('num_workers', 2)
    max_epochs  = experiment_config.get('max_epochs', 50)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_dev, y_dev)):
        X_train_fold, X_val_fold = X_dev[train_idx], X_dev[val_idx]
        y_train_fold, y_val_fold = y_dev[train_idx], y_dev[val_idx]

        # Weighted sampler for class balancing
        class_counts  = np.bincount(y_train_fold)
        class_weights = np.where(class_counts > 0, 1.0 / class_counts, 0.0)
        sample_weights = class_weights[y_train_fold]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

        train_dataset = CustomImageDataset(X_train_fold, y_train_fold, transform=None)
        val_dataset   = CustomImageDataset(X_val_fold,   y_val_fold,   transform=None)

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=sampler, shuffle=False,
            num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0),
        )

        # Fresh model per fold
        model     = OptunaCNN(trial, input_channels=3, num_classes=2).to(device)
        criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

        if optimizer_name == 'Adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
        elif optimizer_name == 'AdamW':
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0)

        if scheduler_name == 'ReduceLROnPlateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
        elif scheduler_name == 'CosineAnnealing':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
        else:
            scheduler = None

        best_fold_f1  = 0.0
        patience      = 8
        patience_ctr  = 0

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
                patience_ctr  = 0
            else:
                patience_ctr += 1
            if patience_ctr >= patience:
                break

            if scheduler_name == 'ReduceLROnPlateau':
                scheduler.step(val_f1)
            elif scheduler is not None:
                scheduler.step()

        fold_scores.append(best_fold_f1)

    return float(np.mean(fold_scores))

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run_optimization(n_trials=20, n_jobs=1, num_workers=2, max_epochs=50,
                     clahe_clip=2.0):

    EXPERIMENT_NAME = 'clahe_kfold_baseline'
    print(f'--- Optuna Experiment: {EXPERIMENT_NAME} ---')
    print(f'Trials={n_trials}  Jobs={n_jobs}  Workers={num_workers}  '
          f'Epochs={max_epochs}  CLAHE clip_limit={clahe_clip}')

    IMG_DIR    = 'parteclasica/classicdata_RGB'
    EXCEL_PATH = '../../Datos/Casos_cancer_red_241104_anon.xlsx'
    if not os.path.exists(EXCEL_PATH):
        EXCEL_PATH = (
            '/Users/user/Documents/Joana/UNI/2025-2026/'
            'proj/qcnn/Datos/Casos_cancer_red_241104_anon.xlsx'
        )

    # 1. Load raw data
    print('Loading dataset...')
    X_raw, y, _ = load_classic_data(IMG_DIR, EXCEL_PATH, target_size=128)

    # 2. Apply CLAHE to ALL images once (before any split)
    print(f'Applying CLAHE (clip_limit={clahe_clip}) to {len(X_raw)} images...')
    X = np.array([apply_clahe(img, clip_limit=clahe_clip) for img in X_raw],
                 dtype=np.float32)
    print('CLAHE complete.')

    # 3. Outer test split (same seed as other optimizers for consistency)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    for dev_idx, test_idx in sss.split(X, y):
        X_dev, X_test = X[dev_idx], X[test_idx]
        y_dev, y_test = y[dev_idx], y[test_idx]

    print(f'Dev (for CV)={X_dev.shape}  Test (hold-out)={X_test.shape}')

    experiment_config = {'num_workers': num_workers, 'max_epochs': max_epochs}

    # 4. Optuna study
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
        lambda trial: objective(trial, X_dev, y_dev, device, experiment_config),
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
    parser.add_argument('--epochs',     type=int,   default=50)
    parser.add_argument('--clahe_clip', type=float, default=2.0,
                        help='CLAHE clip_limit (contrast enhancement ceiling)')
    args = parser.parse_args()

    run_optimization(
        n_trials=args.trials,
        n_jobs=args.jobs,
        num_workers=args.workers,
        max_epochs=args.epochs,
        clahe_clip=args.clahe_clip,
    )
