
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import cv2
import random

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from parteclasica.utils import load_classic_data, apply_clahe

# Configuration
CLASSIC_IMG_DIR = "parteclasica/classicdata_RGB"
EXCEL_PATH = "/Users/user/Documents/Joana/UNI/2025-2026/proj/qcnn/Datos/Casos_cancer_red_241104_anon.xlsx"

def visualize_clahe_effect(target_size=128):
    print(f"\n--- Visualizing for Target Size: {target_size}x{target_size} ---")
    print("Loading data...")
    X, y, matched_info = load_classic_data(CLASSIC_IMG_DIR, EXCEL_PATH, target_size=target_size)
    
    if len(X) == 0:
        print("No images found!")
        return

    # Find one image for Class 1 and one for Class 2
    idx_class1 = np.where(y == 1)[0]
    idx_class2 = np.where(y == 2)[0]
    
    indices_to_show = []
    
    if len(idx_class1) > 0:
        indices_to_show.append(np.random.choice(idx_class1))
    else:
        print("No Class 1 images found.")
        
    if len(idx_class2) > 0:
        indices_to_show.append(np.random.choice(idx_class2))
    else:
        print("No Class 2 images found.")
        
    if not indices_to_show:
        return

    # Plot
    plt.figure(figsize=(12, 4 * len(indices_to_show)))
    
    for i, idx in enumerate(indices_to_show):
        original_img = X[idx] # Float [0,1]
        label = y[idx]
        ref = matched_info[idx]['ref_excel']
        
        # Apply CLAHE
        clahe_img = apply_clahe(original_img, clip_limit=2.0, tile_grid_size=(8,8))
        
        # Row index base
        row = i
        
        # 1. Plot Original Image
        plt.subplot(len(indices_to_show), 4, i*4 + 1)
        plt.imshow(original_img)
        plt.title(f"Class {label}\nOriginal")
        plt.axis('off')
        
        # 2. Plot Original Histogram
        plt.subplot(len(indices_to_show), 4, i*4 + 2)
        plt.hist(original_img.ravel(), bins=50, range=(0,1), color='gray', alpha=0.7)
        plt.title("Orig. Histogram")
        plt.xlim(0, 1)
        
        # 3. Plot CLAHE Image
        plt.subplot(len(indices_to_show), 4, i*4 + 3)
        plt.imshow(clahe_img)
        plt.title(f"Class {label}\nCLAHE")
        plt.axis('off')
        
        # 4. Plot CLAHE Histogram
        plt.subplot(len(indices_to_show), 4, i*4 + 4)
        plt.hist(clahe_img.ravel(), bins=50, range=(0,1), color='blue', alpha=0.7)
        plt.title("CLAHE Histogram")
        plt.xlim(0, 1)
        
    plt.tight_layout()
    plt.show()
    print(f"Visualization for {target_size}x{target_size} complete.")

if __name__ == "__main__":
    # Run for 128x128
    visualize_clahe_effect(target_size=128)
    
    # Run for 28x28
    visualize_clahe_effect(target_size=28)
