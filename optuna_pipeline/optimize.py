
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
from parteclasica.utils import load_classic_data, split_dataset, CustomImageDataset
from parteclasica.models import FocalLoss
from sklearn.metrics import f1_score

# Import local pipeline modules
from optuna_pipeline.utils.cnn_builder import OptunaCNN
from optuna_pipeline.utils.optuna_utils import (
    create_experiment_directory, 
    save_study_results, 
    generate_visualizations
)

def objective(trial, X_train, y_train, X_val, y_val, device, experiment_dir, experiment_config={}):
    """
    Optuna objective function.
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

    # Convert to Custom Datasets with Augmentation
    # Augmentation Policy (Specific requested list)
    train_transform = transforms.Compose([
        transforms.RandomRotation(degrees=20),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1),
    ])

    train_dataset = CustomImageDataset(X_train, y_train, transform=train_transform)
    val_dataset = CustomImageDataset(X_val, y_val, transform=None)

    # Weighted Random Sampler for Class Balancing
    class_counts = np.bincount(y_train)
    class_weights = 1. / class_counts
    # Robust handling if class_counts has 0 (unlikely here but good practice)
    class_weights[class_counts == 0] = 0
    
    sample_weights = class_weights[y_train]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    # 3. Data Loaders (Optimized for Multi-CPU)
    # Use persistent workers if num_workers > 0 to avoid respawn overhead
    # num_workers=2 is a safe default, can be tuned via args
    num_workers = experiment_config.get('num_workers', 2)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        sampler=sampler, # Replaces shuffle=True
        shuffle=False,   # Must be False when using sampler
        num_workers=num_workers,
        pin_memory=True, # Faster transfer to device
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
    
    # 3. Model & Components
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
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50) # 50 epochs max
    else:
        scheduler = None

    # 4. Training Loop
    best_val_f1 = 0.0
    patience = 10
    patience_counter = 0
    max_epochs = 30 # Limit for speed, can be increased
    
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
        
        # Pruning
        trial.report(val_f1, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
            
        # Early Stopping & Best Model Check
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            break
            
        # Scheduler Step
        if scheduler_name == 'ReduceLROnPlateau':
            scheduler.step(val_f1)
        elif scheduler is not None:
            scheduler.step()
            
    return best_val_f1

def run_optimization(n_trials=20, n_jobs=1, num_workers=2):
    """
    Run the optimization pipeline (No Augmentation).
    """
    EXPERIMENT_NAME = "online_augmentation"
    print(f"--- Starting Optuna Experiment: {EXPERIMENT_NAME} ---")
    print(f"Configuration: Trials={n_trials}, Parallel Jobs={n_jobs}, DataLoader Workers={num_workers}")
    
    # 1. Setup Data (Load once to memory)
    # ... (rest of data loading) ...
    # Assuming running from project root
    IMG_DIR = "parteclasica/classicdata_RGB" 
    # Assuming running from project root (Dev/qcnn)
    IMG_DIR = "parteclasica/classicdata_RGB" 
    # Path to Excel: Up 2 levels from Dev/qcnn -> proj/qcnn -> Datos
    EXCEL_PATH = "../../Datos/Casos_cancer_red_241104_anon.xlsx"
    
    if not os.path.exists(EXCEL_PATH):
        # Fallback for local mac absolute path
        EXCEL_PATH = "/Users/user/Documents/Joana/UNI/2025-2026/proj/qcnn/Datos/Casos_cancer_red_241104_anon.xlsx"
    
    # Check if paths exist
    if not os.path.exists(IMG_DIR):
        print(f"Warning: {IMG_DIR} not found. Checking absolute path...")
        # Fallback logic or error
    
    # Load Data using `parteclasica/utils.py`
    try:
        X, y, _ = load_classic_data(IMG_DIR, EXCEL_PATH, target_size=128)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Split (Stratified)
    from sklearn.model_selection import StratifiedShuffleSplit
    
    # Train/Test Split (85/15)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    for train_idx, test_idx in sss.split(X, y):
        X_temp, X_test = X[train_idx], X[test_idx]
        y_temp, y_test = y[train_idx], y[test_idx]
        
    # Train/Val Split (from 85% -> ~70/15 original)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
    for train_idx, val_idx in sss_val.split(X_temp, y_temp):
        X_train, X_val = X_temp[train_idx], X_temp[val_idx]
        y_train, y_val = y_temp[train_idx], y_temp[val_idx]
        
    print(f"Data Shapes: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")
    
    # Config object to pass to objective
    experiment_config = {
        'num_workers': num_workers
    }
    
    # 2. Setup Optuna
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
    
    # On multi-CPU server, we typically use CPU or multiple GPUs. 
    # If standard CPU server, use 'cpu'.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Optimizing on {device}...")
    
    # 3. Run Optimization (Parallel)
    # n_jobs=-1 uses all available cores, but be careful with memory!
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, X_val, y_val, device, experiment_dir, experiment_config),
        n_trials=n_trials,
        n_jobs=n_jobs, 
        show_progress_bar=True
    )

    
    # 4. Save Results
    print("Saving results...")
    save_study_results(study, experiment_dir)
    generate_visualizations(study, experiment_dir)
    
    print(f"Experiment Complete! Results in {experiment_dir}")
    print(f"Best F1: {study.best_value:.4f}")
    print(f"Best Params: {study.best_params}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=10, help='Number of trials')
    parser.add_argument('--jobs', type=int, default=1, help='Number of parallel jobs (CPU cores) to use. Set -1 to use all.')
    parser.add_argument('--workers', type=int, default=2, help='Number of DataLoader workers per job.')
    args = parser.parse_args()
    
    run_optimization(n_trials=args.trials, n_jobs=args.jobs, num_workers=args.workers)
