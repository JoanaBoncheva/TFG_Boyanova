import os
import pickle
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import roc_auc_score, roc_curve, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import json


# PARAMETERS
IMG_FOLDER = "./quantum_output_RGB"   
LABEL_FOLDER = "./quantum_pkl_data_RGB" 
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# LOAD LABELS FROM quantum_pkl_data
def load_labels_from_file(path):
    labels = pickle.load(open(path, "rb"))
    return {i: int(l) for i, l in enumerate(labels)}

train_labels = load_labels_from_file(os.path.join(LABEL_FOLDER, "train_labels.pkl"))
val_labels   = load_labels_from_file(os.path.join(LABEL_FOLDER, "val_labels.pkl"))
test_labels  = load_labels_from_file(os.path.join(LABEL_FOLDER, "test_labels.pkl"))

print(f"Train labels: {len(train_labels)}, Val labels: {len(val_labels)}, Test labels: {len(test_labels)}")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def evaluate_and_save(loader, dataset_name):
    model.eval()

    save_dir = f"results/quantum_eval_results/RGB/{dataset_name}"
    ensure_dir(save_dir)

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            preds = outputs.argmax(1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # ---------- ACCURACY ----------
    acc = 100 * np.mean(all_preds == all_labels)
    print(f"\n--- {dataset_name.upper()} METRICS ---")
    print(f"Accuracy: {acc:.2f}%")

    # Save accuracy & summary
    summary = {
        "accuracy": float(acc),
        "num_samples": len(all_labels),
        "num_classes": len(set(train_labels.values()))
    }
    with open(f"{save_dir}/metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    # ---------- CLASSIFICATION REPORT ----------
    report = classification_report(all_labels, all_preds, zero_division=0)
    print(report)

    with open(f"{save_dir}/classification_report.txt", "w") as f:
        f.write(report)

    # ---------- SAVE RAW ARRAYS ----------
    np.save(f"{save_dir}/preds.npy", all_preds)
    np.save(f"{save_dir}/labels.npy", all_labels)
    np.save(f"{save_dir}/probs.npy", all_probs)

    # ---------- CONFUSION MATRIX ----------
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples')
    plt.title(f"Confusion Matrix - {dataset_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/confusion_matrix.png", dpi=150)
    plt.close()

    # ---------- ROC CURVE ----------
    num_classes = len(set(train_labels.values()))
    if num_classes == 2:
        auc = roc_auc_score(all_labels, all_probs[:, 1])
        fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
        plt.plot([0, 1], [0, 1], "k--")
        plt.title(f"ROC Curve - {dataset_name}")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/roc_curve.png", dpi=150)
        plt.close()

        with open(f"{save_dir}/roc_auc.txt", "w") as f:
            f.write(f"AUC = {auc:.4f}\n")

        print(f"AUC: {auc:.4f}")

    return acc



# DATASET
class QuantumFeatureDatasetRGB(Dataset):
    def __init__(self, folder_path, labels_dict):
        self.pkl_files = sorted([
            os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith(".pkl")
        ])
        self.labels_dict = labels_dict

    def __len__(self):
        return len(self.pkl_files)

    def __getitem__(self, idx):
        pkl_file = self.pkl_files[idx]
        feat = pickle.load(open(pkl_file, "rb"))  # shape (14,14,24)
        feat = np.transpose(feat, (2,0,1))        # -> (24,14,14)
        feat = torch.tensor(feat, dtype=torch.float32)

        # Extract index from filename
        base = os.path.basename(pkl_file)
        idx_num = int(base.split('_')[1].split('.')[0])
        label = torch.tensor(self.labels_dict[idx_num] - 1, dtype=torch.long)
        return feat, label



# ===========================
# MODEL
# ===========================
class SlightlyDeeperQuantumCNN_RGB(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(24, 32, 3, padding=1),  # input channels = 24
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),  # 14 -> 7

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),  # 7 -> 3

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2),  # 3 -> 1

            nn.Dropout2d(0.3)
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


# ===========================
# DATA LOADERS
# ===========================
train_dataset = QuantumFeatureDatasetRGB(os.path.join(IMG_FOLDER,"train"), train_labels)
val_dataset   = QuantumFeatureDatasetRGB(os.path.join(IMG_FOLDER,"validation"), val_labels)
test_dataset  = QuantumFeatureDatasetRGB(os.path.join(IMG_FOLDER,"test"), test_labels)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# ===========================
# MODEL, LOSS, OPTIMIZER
# ===========================
num_classes = len(set(train_labels.values()))
model = SlightlyDeeperQuantumCNN_RGB(num_classes=num_classes).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=7)


# ===========================
# TRAINING LOOP
# ===========================
train_losses, val_losses = [], []
train_accs, val_accs = [], []

best_val_acc = 0
patience_counter = 0
patience = 15

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        train_correct += (outputs.argmax(1) == labels).sum().item()
        train_total += labels.size(0)
    
    train_loss /= len(train_loader)
    train_acc = 100 * train_correct / train_total

    # Save train metrics
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # VALIDATION
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            val_correct += (outputs.argmax(1) == labels).sum().item()
            val_total += labels.size(0)
    
    val_loss /= len(val_loader)
    val_acc = 100 * val_correct / val_total

    # Save validation metrics
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    print(f"Epoch {epoch+1}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    scheduler.step(val_loss)
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'best_quantum_cnn.pth')
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

# ===========================
# EVALUATION
# ===========================

train_acc_final = evaluate_and_save(train_loader, "train")
val_acc_final   = evaluate_and_save(val_loader, "validation")

# Load best model before evaluating test
model.load_state_dict(torch.load("best_quantum_cnn.pth"))
test_acc_final = evaluate_and_save(test_loader, "test")



all_preds = []
all_labels = []
all_probs = []  # for ROC

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        preds = outputs.argmax(1)

        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

all_probs = np.array(all_probs)
all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
"""

# Accuracy & classification
test_acc = 100 * np.sum(all_preds == all_labels) / len(all_labels)
print(f"\nTest Accuracy: {test_acc:.2f}%")
print(classification_report(all_labels, all_preds, zero_division=0))


# Confusion matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - Quantum CNN")
plt.show()

"""
# Training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_losses, label='Train Loss', linewidth=2, color='#2E86AB')
ax1.plot(val_losses, label='Val Loss', linewidth=2, color='#A23B72')
ax1.set_xlabel('Epoch', fontsize=11)
ax1.set_ylabel('Loss', fontsize=11)
ax1.set_title('Training and Validation Loss', fontsize=12, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3, linestyle='--')

ax2.plot(train_accs, label='Train Accuracy', linewidth=2, color='#2E86AB')
ax2.plot(val_accs, label='Val Accuracy', linewidth=2, color='#A23B72')
ax2.set_xlabel('Epoch', fontsize=11)
ax2.set_ylabel('Accuracy (%)', fontsize=11)
ax2.set_title('Training and Validation Accuracy', fontsize=12, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('results/quantum_eval_results/RGB/training_curves_quantum_cnn.png', dpi=150, bbox_inches='tight')
plt.show()

# ROC Curve & AUC (binary classification only)
num_classes = len(set(train_labels.values()))
if num_classes == 2:
    auc = roc_auc_score(all_labels, all_probs[:, 1])
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs[:, 1])

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2.5, label=f'ROC curve (AUC = {auc:.3f})', color='#2E86AB')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.6)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Test Set (Quantum CNN)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='lower right')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig('results/quantum_eval_results/RGB/general_roc_curve_test_quantum_cnn.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nAUC-ROC Score: {auc:.4f}")

print("\nAll evaluation visualizations saved.")
