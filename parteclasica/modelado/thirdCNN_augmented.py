import os
import pandas as pd
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import unicodedata
from torchvision import transforms
import torch.nn.functional as F
from collections import Counter

IMG_DIR = "classicdata"
EXCEL_PATH = "/Users/user/Documents/Joana/UNI/2025-2026/proj/qcnn/Datos/Casos_cancer_red_241104_anon.xlsx"
IMG_SIZE = 128
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

"""
# ===========================
# FOCAL LOSS
# ===========================

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        return focal_loss
"""

# Dataset con aumentacion
class GrayscaleOralCancerDataset(Dataset):
    def __init__(self, images, labels, augment=False):
        self.images = images
        self.labels = labels
        self.augment = augment

        if augment:
            # Aumentación clásica inspirada en el TFM (7 transformaciones)
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomApply([
                    transforms.RandomRotation(degrees=15),              
                    transforms.RandomHorizontalFlip(p=0.5),             
                    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  
                    transforms.ColorJitter(brightness=0.3, contrast=0.3),      
                    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.9, 1.0)),  
                    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),  
                    transforms.RandomApply([transforms.RandomAdjustSharpness(sharpness_factor=1.5)], p=0.3) 
                ], p=0.8),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
        else:
            # Transformación base sin aumentación
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]

        if len(img.shape) == 3:
            img = img.mean(axis=2)

        img = (img * 255).astype(np.uint8)
        img = self.transform(img)
        return img, label


# Modelo ajustado para 128x128
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout_conv = nn.Dropout2d(0.3)
        self.dropout_fc = nn.Dropout(0.5)
        
        # Para 128x128: después de 3 pools → 16×16
        self.fc1 = nn.Linear(128 * 16 * 16, 256)
        self.fc2 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.dropout_conv(x)
        
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout_conv(x)
        
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.dropout_conv(x)
        
        x = x.view(x.size(0), -1)
        x = self.dropout_fc(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


def normalize_string(s):
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return s.lower().strip()

def load_image_grayscale(path, target_size=128):
    img = Image.open(path).convert("L")
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)
    
    w, h = img.size
    max_side = max(w, h)
    delta_w = max_side - w
    delta_h = max_side - h
    padding = (delta_w // 2, delta_h // 2, delta_w - delta_w // 2, delta_h - delta_h // 2)
    img = ImageOps.expand(img, padding, fill=0)
    img = img.resize((target_size, target_size), Image.LANCZOS)
    
    return np.array(img, dtype=np.float32) / 255.0

print("Loading images...")
all_images = {}
filename_to_path = {}

for f in os.listdir(IMG_DIR):
    if f.lower().endswith((".jpg", ".jpeg", ".png")):
        full_path = os.path.join(IMG_DIR, f)
        try:
            img = load_image_grayscale(full_path)
            all_images[full_path] = img
            
            base_name = os.path.splitext(f)[0]
            filename_to_path[f.lower()] = full_path
            filename_to_path[base_name.lower()] = full_path
            filename_to_path[normalize_string(f)] = full_path
            filename_to_path[normalize_string(base_name)] = full_path
            
            if base_name.lower().endswith('_seg'):
                base_without_seg = base_name[:-4]
                filename_to_path[base_without_seg.lower()] = full_path
                filename_to_path[normalize_string(base_without_seg)] = full_path
            else:
                filename_to_path[f"{base_name}_seg".lower()] = full_path
                filename_to_path[normalize_string(f"{base_name}_seg")] = full_path
                
        except Exception as e:
            print(f"Warning: {f}: {e}")

print(f"Loaded {len(all_images)} images")

df = pd.read_excel(EXCEL_PATH)
X_list, y_list = [], []

for idx, row in df.iterrows():
    ref = str(row["Referencia"]).strip().replace("\xa0", "")
    img_path = None
    
    keys_to_try = [
        ref.lower(), f"{ref}.jpg".lower(),
        normalize_string(ref), f"{ref}_seg".lower()
    ]
    
    for key in keys_to_try:
        if key in filename_to_path:
            img_path = filename_to_path[key]
            break
    
    if img_path and img_path in all_images:
        X_list.append(all_images[img_path])
        y_list.append(int(row["Estadio"]))

X = np.array(X_list)
y = np.array(y_list)

classes = np.unique(y)
class_mapping = {stage: idx for idx, stage in enumerate(classes)}
y_indexed = np.array([class_mapping[stage] for stage in y])

print(f"\nOriginal distribution: {Counter(y_indexed)}")
print(f"Total images: {len(X)}")

# ===========================
# SPLIT: Train/Val/Test (60/20/20) SIN repeticiones
# ===========================
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y_indexed, test_size=0.2, random_state=42, stratify=y_indexed
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(f"\nSplit sizes:")
print(f"Train: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Val:   {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
print(f"Test:  {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

print(f"\nTrain distribution: {Counter(y_train)}")
print(f"Val distribution:   {Counter(y_val)}")
print(f"Test distribution:  {Counter(y_test)}")

orig_train_counts = np.bincount(y_train)
inv_freq = 1.0 / orig_train_counts
class_weights = inv_freq / inv_freq.sum() * len(orig_train_counts)
class_weights = torch.FloatTensor(class_weights).to(DEVICE)

print(f"Class weights (before balancing): {class_weights.cpu().numpy()}")

"""

# ===========================
# BALANCEO SOLO EN TRAIN mediante sobremuestreo
# ===========================
max_count = np.bincount(y_train).max()
X_train_balanced = []
y_train_balanced = []

for class_idx in np.unique(y_train):
    class_mask = y_train == class_idx
    X_class = X_train[class_mask]
    y_class = y_train[class_mask]
    
    n_repeats = max_count // len(X_class)
    n_remainder = max_count % len(X_class)
    
    X_repeated = np.concatenate([X_class] * n_repeats + [X_class[:n_remainder]])
    y_repeated = np.concatenate([y_class] * n_repeats + [y_class[:n_remainder]])
    
    X_train_balanced.append(X_repeated)
    y_train_balanced.append(y_repeated)

X_train = np.concatenate(X_train_balanced)
y_train = np.concatenate(y_train_balanced)

print(f"\nBalanced train distribution: {Counter(y_train)}")
print(f"Total train images after balancing: {len(X_train)}")
"""

# Datasets
train_dataset = GrayscaleOralCancerDataset(X_train, y_train, augment=True)  
val_dataset = GrayscaleOralCancerDataset(X_val, y_val, augment=False)
test_dataset = GrayscaleOralCancerDataset(X_test, y_test, augment=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)


# ===========================
# ENTRENAMIENTO
# ===========================
model = SimpleCNN(num_classes=len(classes)).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-3)

#criterion = FocalLoss(alpha=class_weights, gamma=2)
criterion = nn.CrossEntropyLoss(weight=class_weights)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=7)

best_val_acc = 0
patience_counter = 0
patience = 15

train_losses = []
val_losses = []
train_accs = []
val_accs = []

print(f"\n{'='*60}")
print(f"Training on {DEVICE}")
print(f"{'='*60}")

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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        train_loss += loss.item()
        train_correct += (outputs.argmax(1) == labels).sum().item()
        train_total += labels.size(0)
    
    train_loss /= len(train_loader)
    train_acc = 100 * train_correct / train_total
    
    # Validacion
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
    
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)
    
    print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
    
    scheduler.step(val_loss)
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'best_model_classic_augmented.pth')
        print(f"  → Best model saved!")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break


# ===========================
# EVALUACIÓN EN TEST
# ===========================
print(f"\n{'='*60}")
print(f"FINAL EVALUATION ON TEST SET")
print(f"{'='*60}")

model.load_state_dict(torch.load('best_model_classic_augmented.pth'))
model.eval()

all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        preds = outputs.argmax(1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

test_acc = 100. * np.sum(all_preds == all_labels) / len(all_labels)

print(f"Test Accuracy: {test_acc:.2f}%")
print(f"\nClassification Report:")
print(classification_report(
    all_labels, 
    all_preds, 
    target_names=[f"Stage {s}" for s in classes],
    zero_division=0
))


# ===========================
# VISUALIZACIONES
# ===========================

# 1. CONFUSION MATRIX
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    xticklabels=[f"Stage {s}" for s in classes],
    yticklabels=[f"Stage {s}" for s in classes],
    cbar_kws={'label': 'Count'}
)
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.title('Confusion Matrix - Test Set (Augmented)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix_test_classic_augmented.png', dpi=150, bbox_inches='tight')
print("\n✓ Saved: confusion_matrix_test_classic_augmented.png")
plt.show()

# 2. TRAINING CURVES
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
ax2.set_title('Training and Validation Accuracy (Augmented)', fontsize=12, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('training_curves_classic_augmented.png', dpi=150, bbox_inches='tight')
print("✓ Saved: training_curves_classic_augmented.png")
plt.show()

# 3. ROC CURVE
if len(classes) == 2:
    auc = roc_auc_score(all_labels, all_probs[:, 1])
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs[:, 1])
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2.5, label=f'ROC curve (AUC = {auc:.3f})', color='#2E86AB')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier', alpha=0.6)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Test Set (Augmented)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='lower right')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig('roc_curve_test_classic_augmented.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: roc_curve_test_classic_augmented.png")
    plt.show()
    
    print(f"\n{'='*60}")
    print(f"AUC-ROC Score: {auc:.4f}")
    print(f"{'='*60}")

# 4. DISTRIBUCIÓN
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

unique_true, counts_true = np.unique(all_labels, return_counts=True)
ax1.bar([f"Stage {classes[i]}" for i in unique_true], counts_true, color='#2E86AB', alpha=0.7)
ax1.set_ylabel('Count', fontsize=11)
ax1.set_title('True Label Distribution (Test)', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3, axis='y')

unique_pred, counts_pred = np.unique(all_preds, return_counts=True)
ax2.bar([f"Stage {classes[i]}" for i in unique_pred], counts_pred, color='#A23B72', alpha=0.7)
ax2.set_ylabel('Count', fontsize=11)
ax2.set_title('Predicted Label Distribution (Test)', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('label_distribution_test_classic_augmented.png', dpi=150, bbox_inches='tight')
print("✓ Saved: label_distribution_test_classic_augmented.png")
plt.show()

print(f"\n{'='*60}")
print(f"ALL VISUALIZATIONS SAVED")
print(f"{'='*60}")