
import os
import sys
import torch
import torch.nn as nn
import numpy as np
import optuna
import json

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from optuna.pruners import MedianPruner
from parteclasica.utils import load_classic_data, CustomImageDataset
from parteclasica.models import FocalLoss
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import StratifiedShuffleSplit

# Import local pipeline modules
from optuna_pipeline.utils.cnn_builder import OptunaCNN
from optuna_pipeline.utils.optuna_utils import (
    create_experiment_directory, 
    save_study_results, 
    generate_visualizations
)

def objective(trial, X, y, device, experiment_config={}):
    """
    Optuna objective function using Stratified K-Fold Cross-Validation.
    """
    # 1. Hyperparameters
    # Architecture params are handled inside OptunaCNN(trial)
    
    # Training Params
    lr = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [8, 16, 32])
    optimizer_name = trial.suggest_categorical('optimizer', ['Adam', 'AdamW', 'SGD'])
    
    # Weight decay only for AdamW (decoupled weight decay)
    # Adam uses faulty L2 regularization, SGD doesn't need it for this search
    if optimizer_name == 'AdamW':
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-1, log=True)
    else:
        weight_decay = 0.0
    
    # Focal Loss Params
    focal_gamma = trial.suggest_float('focal_gamma', 0.5, 5.0, step=0.5)
    focal_alpha = trial.suggest_float('focal_alpha', 0.1, 0.9, step=0.1)
    
    # Scheduler
    scheduler_name = trial.suggest_categorical('scheduler', ['ReduceLROnPlateau', 'CosineAnnealing', 'None'])

    # 0. Fairness: Set Seed for Reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # K-Fold Cross Validation Setup
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    fold_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        # print(f"  [Fold {fold+1}/{n_splits}]")
        
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        # --- Data Preparation for Fold ---
        
        # Weighted Random Sampler (Recalculate for this fold's training data)
        class_counts = np.bincount(y_train_fold)
        class_weights = 1. / class_counts
        class_weights[class_counts == 0] = 0 # Safety
        sample_weights = class_weights[y_train_fold]
        
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        
        # Datasets (No Augmentation - Baseline)
        # transform=None relies on CustomImageDataset to just convert to Tensor (C,H,W)
        train_dataset = CustomImageDataset(X_train_fold, y_train_fold, transform=None)
        val_dataset = CustomImageDataset(X_val_fold, y_val_fold, transform=None)
        
        num_workers = experiment_config.get('num_workers', 2)
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            sampler=sampler, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0)
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0)
        )
        
        # --- Model Setup ---
        model = OptunaCNN(trial, input_channels=3, num_classes=2).to(device)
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

        # --- Training Loop ---
        best_fold_f1 = 0.0
        patience = 8   # Slightly reduced patience for K-Fold speed
        patience_counter = 0
        max_epochs = experiment_config.get('max_epochs', 50) # Default 50
        
        for epoch in range(max_epochs):
            # TRAIN
            model.train()
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
            # VAL
            model.eval()
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    _, preds = torch.max(outputs, 1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
            
            val_f1 = f1_score(all_labels, all_preds, zero_division=0)
            
            # Early Stopping (Per Fold)
            if val_f1 > best_fold_f1:
                best_fold_f1 = val_f1
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                break
                
            if scheduler_name == 'ReduceLROnPlateau':
                scheduler.step(val_f1)
            elif scheduler is not None:
                scheduler.step()
                
        fold_scores.append(best_fold_f1)
        
        # Optional: Pruning based on intermediate average? 
        # For simplicity in K-Fold, we often report only at the end, 
        # or we could report the mean of completed folds as an intermediate step,
        # but that ignores the epoch progression. 
        # Given the complexity, we will just return the mean at the end.
        
    mean_f1 = np.mean(fold_scores)
    return mean_f1

def run_optimization(n_trials=20, n_jobs=1, num_workers=2, max_epochs=50):
    """
    Run the optimization pipeline (K-Fold Baseline).
    """
    EXPERIMENT_NAME = "kfold_baseline_v2"
    print(f"--- Starting Optuna Experiment: {EXPERIMENT_NAME} (Stratified K-Fold) ---")
    print(f"Configuration: Trials={n_trials}, Parallel Jobs={n_jobs}, DataLoader Workers={num_workers}")
    
    # 1. Setup Data
    # Assuming running from project root
    IMG_DIR = "parteclasica/classicdata_RGB" 
    EXCEL_PATH = "../../Datos/Casos_cancer_red_241104_anon.xlsx"
    
    if not os.path.exists(EXCEL_PATH):
        # Fallback for local mac absolute path
        EXCEL_PATH = "/Users/user/Documents/Joana/UNI/2025-2026/proj/qcnn/Datos/Casos_cancer_red_241104_anon.xlsx"
    
    if not os.path.exists(IMG_DIR):
        print(f"Warning: {IMG_DIR} not found. Checking absolute path...")
    
    try:
        X, y, _ = load_classic_data(IMG_DIR, EXCEL_PATH, target_size=128)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Outer Split (Hold-out Test Set)
    # We still keep a separate test set that the optimizer NEVER sees.
    # 15% Test, 85% Dev (CV)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    for dev_idx, test_idx in sss.split(X, y):
        X_dev, X_test = X[dev_idx], X[test_idx]
        y_dev, y_test = y[dev_idx], y[test_idx]
        
    print(f"Data Shapes: Dev (for CV)={X_dev.shape}, Test (Hold-out)={X_test.shape}")
    
    experiment_config = {
        'num_workers': num_workers,
        'max_epochs': max_epochs
    }
    
    # 3. Setup Optuna
    experiment_dir = create_experiment_directory(EXPERIMENT_NAME)
    db_path = f"sqlite:///{experiment_dir}/optuna_study.db"
    
    storage = optuna.storages.RDBStorage(url=db_path)
    study = optuna.create_study(
        study_name=EXPERIMENT_NAME, 
        direction='maximize', 
        storage=storage, 
        load_if_exists=True,
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Optimizing on {device}...")
    
    study.optimize(
        lambda trial: objective(trial, X_dev, y_dev, device, experiment_config),
        n_trials=n_trials,
        n_jobs=n_jobs, 
        show_progress_bar=True
    )
    
    # 4. Save Results
    print("Saving results...")
    save_study_results(study, experiment_dir)
    generate_visualizations(study, experiment_dir)
    
    print(f"Experiment Complete! Results in {experiment_dir}")
    print(f"Best CV F1: {study.best_value:.4f}")
    print(f"Best Params: {study.best_params}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=10, help='Number of trials')
    parser.add_argument('--jobs', type=int, default=1, help='Number of parallel jobs (CPU cores) to use. Set -1 to use all.')
    parser.add_argument('--workers', type=int, default=2, help='Number of DataLoader workers per job.')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs per fold.')
    args = parser.parse_args()
    
    run_optimization(n_trials=args.trials, n_jobs=args.jobs, num_workers=args.workers, max_epochs=args.epochs)
