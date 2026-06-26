import os
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import unicodedata
from torchvision import transforms
import torch.nn.functional as F

IMG_DIR = "newdata"
EXCEL_PATH = "/Users/user/Documents/Joana/UNI/2025-2026/proj/qcnn/Datos/Casos_cancer_red_241104_anon.xlsx"
IMG_SIZE = 128  
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 5e-5  # bajo - rvitar overfitting
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class GrayscaleOralCancerDataset(Dataset):
    """Dataset optimizado para imágenes en escala de grises"""
    def __init__(self, images, labels, augment=False):
        self.images = images
        self.labels = labels
        self.augment = augment
        
        # Augmentation MUY agresivo para compensar dataset pequeño
        self.train_transform = transforms.Compose([
            transforms.ToPILImage(),
            # Geométricas
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.4),
            transforms.RandomRotation(20),
            transforms.RandomAffine(
                degrees=0, 
                translate=(0.15, 0.15),
                scale=(0.85, 1.15),
                shear=10
            ),
            # Intensidad (crucial para grayscale)
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
            # Elastic deformation (simula variabilidad biológica)
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.ToTensor(),
            # Normalización estándar para grayscale
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        
        self.test_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        
        # Asegurar que está en escala de grises
        if len(img.shape) == 3:
            img = img.mean(axis=2)  # Promediar canales si hay
        
        img = (img * 255).astype(np.uint8)
        
        if self.augment:
            img = self.train_transform(img)
        else:
            img = self.test_transform(img)
        
        return img, label


def normalize_string(s):
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return s.lower().strip()

def load_image_grayscale(path, target_size=128):
    """Carga imagen en escala de grises con mejora de contraste"""
    img = Image.open(path).convert("L")
    
    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # Mejora contraste local - crucial para imágenes médicas
    from PIL import ImageEnhance
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)  # Aumentar contraste
    
    # Padding para mantener aspect ratio
    w, h = img.size
    max_side = max(w, h)
    delta_w = max_side - w
    delta_h = max_side - h
    padding = (delta_w // 2, delta_h // 2, delta_w - delta_w // 2, delta_h - delta_h // 2)
    img = ImageOps.expand(img, padding, fill=0)
    img = img.resize((target_size, target_size), Image.LANCZOS)
    
    return np.array(img, dtype=np.float32) / 255.0

# CNN
class GrayscaleCNN(nn.Module):
    """CNN diseñada para extraer texturas en grayscale"""
    def __init__(self, num_classes):
        super().__init__()
        
        # Más filtros en capas iniciales para capturar texturas
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        
        # Convoluciones adicionales sin pooling (mantener resolución espacial)
        self.conv5 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))  # Global pooling
        
        self.dropout_conv = nn.Dropout2d(0.4)
        self.dropout_fc = nn.Dropout(0.6)
        
        # Capas fully connected
        self.fc1 = nn.Linear(512 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, num_classes)
        
    def forward(self, x):
        # Bloque 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.dropout_conv(x)
        
        # Bloque 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout_conv(x)
        
        # Bloque 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.dropout_conv(x)
        
        # Bloque 4
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.dropout_conv(x)
        
        # Bloque 5 (sin pooling, mantiene detalles)
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.dropout_conv(x)
        
        # Global pooling
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        
        # Fully connected
        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        x = F.relu(self.fc2(x))
        x = self.dropout_fc(x)
        x = self.fc3(x)
        
        return x


print("Step 1: Loading grayscale images with contrast enhancement...")

all_images = {}
filename_to_path = {}

for f in os.listdir(IMG_DIR):
    if f.lower().endswith((".jpg", ".jpeg", ".png")):
        full_path = os.path.join(IMG_DIR, f)
        try:
            img = load_image_grayscale(full_path, IMG_SIZE)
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
            print(f"Warning: Could not load {f}: {e}")

print(f"Loaded {len(all_images)} images")

# Matching con Excel
print("\nStep 2: Matching with Excel...")
df = pd.read_excel(EXCEL_PATH)
X_list, y_list = [], []

for idx, row in df.iterrows():
    ref = str(row["Referencia"]).strip().replace("\xa0", "")
    img_path = None
    
    keys_to_try = [
        ref.lower(), f"{ref}.jpg".lower(), f"{ref}.jpeg".lower(),
        normalize_string(ref), normalize_string(f"{ref}.jpg"),
        f"{ref}_seg".lower(), normalize_string(f"{ref}_seg")
    ]
    
    if '.' in ref:
        ref_no_ext = os.path.splitext(ref)[0]
        keys_to_try.extend([ref_no_ext.lower(), normalize_string(ref_no_ext)])
    
    for key in keys_to_try:
        if key in filename_to_path:
            img_path = filename_to_path[key]
            break
    
    if img_path and img_path in all_images:
        X_list.append(all_images[img_path])
        y_list.append(int(row["Estadio"]))

print(f"Matched {len(X_list)} images")

if len(X_list) == 0:
    print("ERROR: No images matched!")
    exit()

# data prep
X = np.array(X_list)
y = np.array(y_list)

classes = np.unique(y)
class_mapping = {stage: idx for idx, stage in enumerate(classes)}
y_indexed = np.array([class_mapping[stage] for stage in y])

print(f"\nDataset: {X.shape}")
print(f"Stages: {classes}")
print(f"Distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

# Split con más datos para training (dataset pequeño)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y_indexed, test_size=0.25, random_state=42, stratify=y_indexed
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.6, random_state=42, stratify=y_temp
)

print(f"\nTrain: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# Crear datasets
train_dataset = GrayscaleOralCancerDataset(X_train, y_train, augment=True)
val_dataset = GrayscaleOralCancerDataset(X_val, y_val, augment=False)
test_dataset = GrayscaleOralCancerDataset(X_test, y_test, augment=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# modelo y entrenamiento
model = GrayscaleCNN(num_classes=len(classes)).to(DEVICE)

# Optimizer con weight decay fuerte
optimizer = torch.optim.AdamW(
    model.parameters(), 
    lr=LEARNING_RATE, 
    weight_decay=1e-3  # Regularización fuerte
)

# Class weighting
class_counts = np.bincount(y_indexed)
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum() * len(classes)
class_weights = torch.FloatTensor(class_weights).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Label smoothing (reduce overconfidence)
# criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

# Scheduler más agresivo
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.3, patience=8, verbose=True, min_lr=1e-7
)

# Early stopping
best_val_loss = float('inf')
patience_counter = 0
patience = 20

print(f"\n{'='*60}")
print(f"Training on {DEVICE}")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"{'='*60}")

train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(EPOCHS):
    # ====== TRAINING ======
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
        
        # Gradient clipping (estabiliza entrenamiento)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()
    
    train_loss /= len(train_loader)
    train_acc = 100. * train_correct / train_total
    
    # ====== VALIDATION ======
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
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
    
    val_loss /= len(val_loader)
    val_acc = 100. * val_correct / val_total
    
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)
    
    print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
    
    scheduler.step(val_loss)
    
    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'best_model_grayscale.pth')
        print(f"  → Best model saved!")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break


# EVALUACIÓN FINAL

model.load_state_dict(torch.load('best_model_grayscale.pth'))
model.eval()

all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

test_acc = 100. * np.sum(all_preds == all_labels) / len(all_labels)

print(f"\n{'='*60}")
print(f"FINAL TEST RESULTS")
print(f"{'='*60}")
print(f"Test Accuracy: {test_acc:.2f}%")
print(f"\nClassification Report:")
print(classification_report(all_labels, all_preds, 
                           target_names=[f"Stage {s}" for s in classes],
                           zero_division=0))

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[f"Stage {s}" for s in classes],
            yticklabels=[f"Stage {s}" for s in classes])
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix_grayscale.png', dpi=150)
plt.show()

# Training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_losses, label='Train Loss', linewidth=2)
ax1.plot(val_losses, label='Val Loss', linewidth=2)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training and Validation Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(train_accs, label='Train Accuracy', linewidth=2)
ax2.plot(val_accs, label='Val Accuracy', linewidth=2)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Training and Validation Accuracy')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves_grayscale.png', dpi=150)
plt.show()

# AUC para clasificación binaria
if len(classes) == 2:
    auc = roc_auc_score(all_labels, all_probs[:, 1])
    print(f"\nAUC-ROC: {auc:.4f}")
    
    # ROC Curve
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=150)
    plt.show()

print(f"\n{'='*60}")
print(f"Files saved:")
print(f"  - best_model_grayscale.pth")
print(f"  - confusion_matrix_grayscale.png")
print(f"  - training_curves_grayscale.png")
if len(classes) == 2:
    print(f"  - roc_curve.png")
print(f"{'='*60}")