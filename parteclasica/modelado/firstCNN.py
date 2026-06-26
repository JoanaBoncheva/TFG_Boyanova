import os
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

IMG_DIR = "newdata"
EXCEL_PATH = "/Users/user/Documents/Joana/UNI/2025-2026/proj/qcnn/Datos/Casos_cancer_red_241104_anon.xlsx"
IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_image(path, target_size=64):
    img = Image.open(path).convert("L")
    w, h = img.size
    max_side = max(w, h)
    delta_w = max_side - w
    delta_h = max_side - h
    padding = (delta_w // 2, delta_h // 2, delta_w - delta_w // 2, delta_h - delta_h // 2)
    img = ImageOps.expand(img, padding, fill=0)
    img = img.resize((target_size, target_size), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0

# -----------------------------
# LOAD DATA SAFELY
# -----------------------------
df = pd.read_excel(EXCEL_PATH)
X_list, y_list = [], []

missing_ids = []
loaded_img_paths = []

print("ok1")

missing = 0
print("ok2")
for _, row in df.iterrows():
    #idx = str(row["Referencia"]).strip()
    idx = str(row["Referencia"]).strip().replace("\xa0", "")

    img_path = os.path.join(IMG_DIR, f"{idx}.jpg")
    if not os.path.exists(img_path):
        missing += 1
        continue  # skip rows without image
    img = load_image(img_path, IMG_SIZE)

    if img_path is None:
        missing_ids.append(idx)  
        continue

    X_list.append(img)
    y_list.append(int(row["Estadio"]))  
    loaded_img_paths.append(img_path)

print("ok3")
print(f"Loaded {len(X_list)} images, skipped {missing} missing entries")

# X_list and img_paths are the ones actually loaded
loaded_paths = set(loaded_img_paths)  # make sure you saved the full path when loading

# All files in the folder (filter to image extensions)
all_files = set(
    os.path.join(IMG_DIR, f) 
    for f in os.listdir(IMG_DIR) 
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
)

# Files in folder NOT loaded
not_loaded_files = list(all_files - loaded_paths)

print(f"Total files in folder: {len(all_files)}")
print(f"Total files loaded: {len(loaded_paths)}")
print(f"Files not loaded: {len(not_loaded_files)}")
print("First 10 not loaded files:", not_loaded_files[:10])

# Convert to DataFrame
df_not_loaded = pd.DataFrame(not_loaded_files, columns=['not_loaded_files'])

# Save to Excel
df_not_loaded.to_excel('not_loaded_images.xlsx', index=False)

print("Excel file 'not_loaded_images.xlsx' created successfully!")

y_array = np.array(y_list)  # convert to NumPy array if not already

# Count how many images per stage
unique, counts = np.unique(y_array, return_counts=True)

# Plot bar chart
plt.figure(figsize=(6,4))
plt.bar(unique.astype(str), counts, color=['skyblue', 'salmon'])
plt.xlabel('Stage')
plt.ylabel('Number of images')
plt.title('Distribution of Stage Variable (Loaded Images)')
plt.show()

# -----------------------------
# REINDEX LABELS TO 0..num_classes-1
# -----------------------------
y_list = np.array(y_list)
classes, y = np.unique(y_list, return_inverse=True)

X = np.stack(X_list)[:, None, :, :]  # N,1,H,W

# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                    random_state=0,
                                                    stratify=y)
X_train, X_test = torch.tensor(X_train), torch.tensor(X_test)
y_train, y_test = torch.tensor(y_train), torch.tensor(y_test)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE)

# -----------------------------
# SMALL CNN
# -----------------------------
model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(32 * (IMG_SIZE // 4) * (IMG_SIZE // 4), 64), nn.ReLU(),
    nn.Linear(64, len(np.unique(y)))
).to(DEVICE)

opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        opt.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS}, loss={total_loss/len(train_loader):.4f}")

model.eval()
correct = total = 0
with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        preds = model(xb).argmax(1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)

print(f"Test accuracy: {correct/total:.2%}")
