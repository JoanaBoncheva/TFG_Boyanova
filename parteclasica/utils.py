import os
import pandas as pd
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import unicodedata
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from skimage.feature import graycomatrix, graycoprops
from skimage.color import rgb2gray
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import TensorDataset, DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    matthews_corrcoef, confusion_matrix, average_precision_score, roc_auc_score,
    precision_recall_curve, roc_curve, auc
)
import time


def _snapshot_trainable_state(model):
    """
    Store a CPU copy of trainable parameters for weight-change diagnostics.
    """
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def collect_parameter_stats(model, previous_state=None, trainable_only=True):
    """
    Collect lightweight per-parameter statistics for training diagnostics.

    Args:
        model: PyTorch model to inspect.
        previous_state (dict | None): Optional CPU tensors from a previous epoch.
        trainable_only (bool): If True, skip frozen parameters.

    Returns:
        list[dict]: One row per parameter tensor.
    """
    rows = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            if trainable_only and not param.requires_grad:
                continue

            values = param.detach().cpu().float()
            flat = values.reshape(-1)
            weight_norm = torch.linalg.vector_norm(flat).item()
            previous_l2_norm = np.nan
            update_norm = np.nan
            update_ratio = np.nan

            if previous_state is not None and name in previous_state:
                prev = previous_state[name].float().reshape(-1)
                if prev.numel() == flat.numel():
                    delta = flat - prev
                    update_norm = torch.linalg.vector_norm(delta).item()
                    previous_l2_norm = torch.linalg.vector_norm(prev).item()
                    update_ratio = update_norm / (previous_l2_norm + 1e-12)

            rows.append({
                'name': name,
                'num_params': int(flat.numel()),
                'mean': float(flat.mean().item()),
                'std': float(flat.std(unbiased=False).item()) if flat.numel() > 1 else 0.0,
                'abs_max': float(flat.abs().max().item()),
                'l2_norm': float(weight_norm),
                'previous_l2_norm': float(previous_l2_norm) if not np.isnan(previous_l2_norm) else np.nan,
                'update_norm': float(update_norm) if not np.isnan(update_norm) else np.nan,
                'update_ratio': float(update_ratio) if not np.isnan(update_ratio) else np.nan,
                'trainable': bool(param.requires_grad),
            })
    return rows


def collect_gradient_stats(model, trainable_only=True):
    """
    Collect per-parameter gradient statistics after backward().
    """
    rows = []
    for name, param in model.named_parameters():
        if trainable_only and not param.requires_grad:
            continue
        if param.grad is None:
            continue

        grad = param.grad.detach().cpu().float().reshape(-1)
        rows.append({
            'name': name,
            'num_params': int(grad.numel()),
            'mean': float(grad.mean().item()),
            'std': float(grad.std(unbiased=False).item()) if grad.numel() > 1 else 0.0,
            'abs_max': float(grad.abs().max().item()),
            'l2_norm': float(torch.linalg.vector_norm(grad).item()),
        })
    return rows


def _pretty_parameter_name(name):
    """
    Make DenseNet parameter names readable in compact plot legends.
    """
    if name.startswith('densenet.features.denseblock'):
        parts = name.split('.')
        block = parts[2].replace('denseblock', 'B')
        layer = next((p.replace('denselayer', 'L') for p in parts if p.startswith('denselayer')), '')
        op = next((p for p in parts if p.startswith('conv') or p.startswith('norm')), '')
        suffix = 'pesos' if name.endswith('.weight') else 'sesgo' if name.endswith('.bias') else ''
        return ' '.join(part for part in [block, layer, op, suffix] if part)

    if name.startswith('densenet.features.transition'):
        parts = name.split('.')
        transition = parts[2].replace('transition', 'T')
        op = next((p for p in parts if p.startswith('conv') or p.startswith('norm')), '')
        suffix = 'pesos' if name.endswith('.weight') else 'sesgo' if name.endswith('.bias') else ''
        return ' '.join(part for part in [transition, op, suffix] if part)

    if name.startswith('densenet.classifier'):
        suffix = 'pesos' if name.endswith('.weight') else 'sesgo' if name.endswith('.bias') else ''
        return f'Clasificador {suffix}'.strip()

    return name.replace('weight', 'pesos').replace('bias', 'sesgo')


def _metric_label(metric):
    metric_labels = {
        'update_norm': 'Norma del cambio',
        'update_ratio': 'Ratio de cambio',
        'l2_norm': 'Norma L2',
        'abs_max': 'Maximo absoluto',
        'std': 'Desviacion tipica',
        'mean': 'Media',
    }
    return metric_labels.get(metric, metric.replace('_', ' ').title())


def _save_figure_if_requested(fig, save_path):
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')


def collect_weight_histograms(model, parameter_stats=None, trainable_only=True, bins=40, top_n=8):
    """
    Store compact per-parameter weight histograms.

    Only histogram counts and bin edges are kept; raw weight tensors are not
    stored in history.
    """
    if parameter_stats is None:
        parameter_stats = collect_parameter_stats(model, trainable_only=trainable_only)

    if not parameter_stats:
        return []

    stats_df = pd.DataFrame(parameter_stats).replace([np.inf, -np.inf], np.nan)
    rank_metric = 'update_norm' if 'update_norm' in stats_df.columns else 'l2_norm'
    if stats_df[rank_metric].notna().any():
        selected_names = (
            stats_df.sort_values(rank_metric, ascending=False)
            .head(top_n)['name']
            .tolist()
        )
    else:
        selected_names = (
            stats_df.sort_values('l2_norm', ascending=False)
            .head(top_n)['name']
            .tolist()
        )

    stat_by_name = {row['name']: row for row in parameter_stats}
    rows = []
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in selected_names:
                continue
            if trainable_only and not param.requires_grad:
                continue

            values = param.detach().cpu().float().reshape(-1).numpy()
            counts, bin_edges = np.histogram(values, bins=bins)
            stats = stat_by_name.get(name, {})
            rows.append({
                'name': name,
                'label': _pretty_parameter_name(name),
                'counts': counts.astype(int).tolist(),
                'bin_edges': bin_edges.astype(float).tolist(),
                'num_params': int(values.size),
                'mean': float(stats.get('mean', np.mean(values))),
                'std': float(stats.get('std', np.std(values))),
                'abs_max': float(stats.get('abs_max', np.max(np.abs(values)))),
                'l2_norm': float(stats.get('l2_norm', np.linalg.norm(values))),
                'update_norm': float(stats.get('update_norm', np.nan)),
            })

    return rows

class CustomImageDataset(Dataset):
    """
    Custom Dataset to handle numpy images and apply torchvision transforms.
    """
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # images are (H, W, 3) or (N, H, W, 3) - idx gives (H, W, 3)
        # Verify shape and convert to PIL for torchvision transforms if needed, 
        # but usually transforms accept Tensor or PIL. 
        # Our images are float [0,1].
        
        image = self.images[idx]
        label = self.labels[idx]
        
        # Convert to Tensor (H, W, C) -> (C, H, W)
        # Note: If using torchvision.transforms, most expect PIL or Tensor (C, H, W).
        # Our images are numpy float32 (H, W, C).
        
        # Convert to tensor
        if not torch.is_tensor(image):
             image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) # (H,W,C)->(C,H,W)
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)

def normalize_string(s):
    """
    Normalize string by removing accents and converting to lowercase.
    """
    if not isinstance(s, str):
        return str(s)
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return s.lower().strip()

# ... (existing functions) ...

# Advanced EDA Plots

def plot_haralick_features(images, labels, distance=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    """
    Compute and plot Haralick texture features (Contrast, Homogeneity, Energy, Correlation).
    """
    print("Computing Haralick features...")
    features = {
        'contrast': [],
        'homogeneity': [],
        'energy': [],
        'correlation': [],
        'label': []
    }
    
    for img, label in zip(images, labels):
        # Convert to grayscale and uint8 [0, 255]
        if img.ndim == 3:
            gray = rgb2gray(img)
        else:
            gray = img
            
        # Ensure img is [0, 255] uint8
        if gray.max() <= 1.0:
            gray = (gray * 255).astype(np.uint8)
        else:
            gray = gray.astype(np.uint8)
            
        # Compute GLCM
        glcm = graycomatrix(gray, distances=distance, angles=angles, levels=256, symmetric=True, normed=True)
        
        features['contrast'].append(graycoprops(glcm, 'contrast').mean())
        features['homogeneity'].append(graycoprops(glcm, 'homogeneity').mean())
        features['energy'].append(graycoprops(glcm, 'energy').mean())
        features['correlation'].append(graycoprops(glcm, 'correlation').mean())
        features['label'].append(label)
        
    df = pd.DataFrame(features)
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    metrics = ['contrast', 'homogeneity', 'energy', 'correlation']
    
    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        sns.boxplot(x='label', y=metric, data=df, ax=ax, palette="Set2")
        ax.set_title(f"Haralick {metric.capitalize()}")
        
    plt.tight_layout()
    plt.show()

def plot_mean_variance_images(images, labels, class_names=None):
    """
    Compute and plot Mean and Variance images per class to detect spatial bias.
    """
    print("Computing Mean and Variance images...")
    unique_labels = np.unique(labels)
    
    if class_names is None:
        class_names = {l: f"Class {l}" for l in unique_labels}
        
    fig, axes = plt.subplots(len(unique_labels), 2, figsize=(10, 5 * len(unique_labels)))
    if len(unique_labels) == 1:
        axes = [axes] # Handle single class case
        
    for i, label in enumerate(unique_labels):
        # Get images for this class
        class_imgs = images[labels == label]
        
        # Convert to float for stats if not already
        # Assuming shape (N, H, W, 3) or (N, H, W)
        mean_img = np.mean(class_imgs, axis=0)
        std_img = np.std(class_imgs, axis=0)
        
        # If RGB, take mean across channels for visualization ease (or show RGB mean)
        # Variance is clearer in grayscale usually, but let's show RGB Mean and Grayscale Variance magnitude
        if mean_img.ndim == 3:
             var_img_vis = np.mean(std_img, axis=2) # Average std across channels
        else:
             var_img_vis = std_img
             
        # Plot Mean
        ax_mean = axes[i][0]
        ax_mean.imshow(mean_img.clip(0, 1))
        ax_mean.set_title(f"{class_names[label]} - Mean Image")
        ax_mean.axis('off')
        
        # Plot Variance (Heatmap)
        ax_var = axes[i][1]
        im = ax_var.imshow(var_img_vis, cmap='hot')
        ax_var.set_title(f"{class_names[label]} - Variance/Std Dev")
        ax_var.axis('off')
        plt.colorbar(im, ax=ax_var)
        
    plt.tight_layout()
    plt.show()

def plot_tsne(images, labels, perplexity=30, n_iter=1000, clahe=0):
    """
    Visualize data in 2D using t-SNE.
    
    Args:
        images: Array of images.
        labels: Array of labels.
        perplexity: t-SNE perplexity.
        n_iter: Maximum number of iterations for t-SNE.
        clahe (int/bool): If 1/True, apply CLAHE to images before t-SNE.
    """
    print("Running t-SNE dimensionality reduction...")
    
    # 1. Apply CLAHE if requested
    if clahe:
        print("Applying CLAHE preprocessing before t-SNE...")
        processed_images = []
        for img in images:
            processed_images.append(apply_clahe(img, clip_limit=2.0))
        images = np.array(processed_images)
        title_suffix = " (with CLAHE)"
    else:
        title_suffix = ""
    
    # Flatten images
    N = len(images)
    X_flat = images.reshape(N, -1)
    
    # Optional: PCA reduction first if dimensions are huge
    if X_flat.shape[1] > 512:
        print(f"Reducing dimensions with PCA first (from {X_flat.shape[1]} to 50)...")
        pca = PCA(n_components=50)
        X_pca = pca.fit_transform(X_flat)
    else:
        X_pca = X_flat
        
    # t-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=n_iter, random_state=42)
    X_tsne = tsne.fit_transform(X_pca)
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=X_tsne[:,0], y=X_tsne[:,1], hue=labels, palette="tab10", s=60)
    plt.title(f"t-SNE Visualization (Perplexity={perplexity}){title_suffix}")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(title="Class")
    plt.grid(True, alpha=0.3)
    plt.show()

def apply_clahe(image_array, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).
    
    Args:
        image_array (np.array): Input image. Can be (H,W) grayscale or (H,W,3) RGB.
                                Values can be float [0,1] or uint8 [0,255].
        clip_limit (float): Threshold for contrast limiting. Default 2.0.
        tile_grid_size (tuple): Size of grid for histogram equalization. Default (8,8).
        
    Returns:
        np.array: Equalized image with same dtype and range as input.
    """
    # Check input type and range
    is_float = False
    if image_array.dtype.kind == 'f':
        is_float = True
        # Convert to uint8 [0, 255]
        img_uint8 = (image_array * 255).clip(0, 255).astype(np.uint8)
    else:
        img_uint8 = image_array.astype(np.uint8)
        
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    # Grayscale
    if img_uint8.ndim == 2:
        output_uint8 = clahe.apply(img_uint8)
    
    # RGB
    elif img_uint8.ndim == 3 and img_uint8.shape[2] == 3:
        # Convert to LAB
        img_lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(img_lab)
        
        # Apply CLAHE to L channel
        l_eq = clahe.apply(l)
        
        # Merge and convert back to RGB
        img_lab_eq = cv2.merge((l_eq, a, b))
        output_uint8 = cv2.cvtColor(img_lab_eq, cv2.COLOR_LAB2RGB)
        
    else:
        # Unknown format, return as is or raise error
        return image_array
        
    # Return in original format
    if is_float:
        return output_uint8.astype(np.float32) / 255.0
    else:
        return output_uint8

def load_and_preprocess_image(path, target_size=128):
    """
    Load an image, apply contrast enhancement, pad to square (Replicate), and resize.
    
    Args:
        path (str): Path to the image file.
        target_size (int): Size to resize the image to (target_size x target_size).
        
    Returns:
        np.array: Preprocessed image as a numpy array with values in [0, 1].
    """
    img = Image.open(path).convert("RGB")

    # Enhance contrast (factor 1.5 matches previous model logic)
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)
    
    # Convert to NumPy for OpenCV operations
    img_np = np.array(img)

    # Padding to square (Replicate Edge Pixels)
    h, w = img_np.shape[:2]
    max_side = max(w, h)
    delta_w = max_side - w
    delta_h = max_side - h
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)
    
    img_padded = cv2.copyMakeBorder(
        img_np, 
        top, bottom, left, right, 
        cv2.BORDER_REPLICATE
    )

    # Resize using LANCZOS (OpenCV equivalent)
    img_resized = cv2.resize(img_padded, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)

    return img_resized.astype(np.float32) / 255.0

def load_classic_data(img_dir, excel_path, target_size=128):
    """
    Load matched images and labels from the classic dataset (ROI).
    
    Args:
        img_dir (str): Directory containing the images.
        excel_path (str): Path to the Excel file with labels.
        target_size (int): Size to resize images to.
        
    Returns:
        tuple: (X, y, matched_info)
            X: numpy array of images (N, target_size, target_size, 3)
            y: numpy array of labels of shape (N,)
            matched_info: List of dicts containing metadata for each match.
    """
    print(f"Loading classic data from {img_dir}...")
    
    # 1. Index all images in directory
    all_images = {}
    filename_to_path = {}
    
    if not os.path.exists(img_dir):
         raise FileNotFoundError(f"Image directory not found: {img_dir}")
    
    # List files
    files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    
    for f in files:
        full_path = os.path.join(img_dir, f)
        base_name = os.path.splitext(f)[0]
        
        # Store paths indexed by various key versions for robust matching
        filename_to_path[f.lower()] = full_path
        filename_to_path[base_name.lower()] = full_path
        filename_to_path[normalize_string(f)] = full_path
        filename_to_path[normalize_string(base_name)] = full_path

    # 2. Iterate Excel and match
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Excel file not found: {excel_path}")
        
    df = pd.read_excel(excel_path)
    X_list = []
    y_list = []
    matched_info = []
    
    for idx, row in df.iterrows():
        ref = str(row["Referencia"]).strip().replace("\xa0", "")
        img_path = None
        
        # Try matching strategies

        keys_to_try = [
            ref.lower(),
            f"{ref}.jpg".lower(),
            normalize_string(ref)
        ]
        
        for key in keys_to_try:
            if key in filename_to_path:
                img_path = filename_to_path[key]
                break
        
        # Robust fallback: Try stripping common suffixes from the Excel reference
        if not img_path:
            clean_ref = normalize_string(ref).replace("_seg", "").replace("seg", "").strip()
            # Try again with clean ref
            keys_retry = [
                clean_ref,
                f"{clean_ref}.jpg",
                normalize_string(clean_ref)
            ]
            for key in keys_retry:
                if key in filename_to_path:
                    img_path = filename_to_path[key]
                    break

        if img_path:
            try:
                img = load_and_preprocess_image(img_path, target_size=target_size)
                label = int(row["Estadio"])
                # Map 1 -> 0 (Non-Advanced), 2 -> 1 (Advanced)
                # Assuming Estadio 1 is early/non-advanced and 2 is advanced based on unique values [1, 2]
                if label == 1:
                    label = 0
                elif label == 2:
                    label = 1
                else:
                    # Fallback or keep as is? If unique is only [1, 2], this covers it.
                    # But just in case subtract 1 if it's strictly 1-based index
                    label = label - 1
                
                # ys.append(label) # REMOVE THIS LINE - ys is undefined
                X_list.append(img)
                y_list.append(label)
                matched_info.append({
                    "ref_excel": ref,
                    "img_path": img_path,
                    "stage": int(row["Estadio"]),
                    "original_row_idx": idx
                })
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")

    if len(X_list) == 0:
        print("Warning: No images matched!")
        return np.array([]), np.array([]), []

    X = np.array(X_list)
    y = np.array(y_list)
    
    print(f"Loaded {len(X)} matched images from classic data.")
    return X, y, matched_info

def load_original_data(base_dir, excel_path):
    """
    Load original images (no resizing) and labels matching the Excel file.
    Matches based on subfolder names in base_dir.
    
    Args:
        base_dir (str): Root directory containing subfolders (e.g. segmentacion_resultados).
        excel_path (str): Path to the Excel file.
        
    Returns:
        tuple: (X, y, matched_info)
            X: List of numpy arrays (images in original resolution).
            y: numpy array of labels.
            matched_info: List of dicts with metadata.
    """
    print(f"Loading original data from {base_dir}...")
    
    if not os.path.exists(base_dir):
        raise FileNotFoundError(f"Base directory not found: {base_dir}")
        
    # 1. Index available subfolders
    # Store normalized versions for easier matching
    folder_paths = {}
    folder_list = []
    
    for entry in os.listdir(base_dir):
        full_path = os.path.join(base_dir, entry)
        if os.path.isdir(full_path):
            norm_name = normalize_string(entry)
            folder_paths[entry.lower()] = full_path
            folder_paths[norm_name] = full_path
            
            # Keep track of all folders for fuzzy search
            folder_list.append({
                "original": entry,
                "clean": norm_name.replace(" ", "").replace("_", "").replace("-", ""),
                "full_path": full_path
            })

    # 2. Match with Excel
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Excel file not found: {excel_path}")
        
    df = pd.read_excel(excel_path)
    X_list = []
    y_list = []
    matched_info = []

    for idx, row in df.iterrows():
        ref = str(row["Referencia"]).strip().replace("\xa0", "")
        folder_path = None
        
        # Strategy 1: Direct Exact/Normalized Match
        keys_to_try = [
            ref.lower(),
            normalize_string(ref)
        ]
        
        for key in keys_to_try:
            if key in folder_paths:
                folder_path = folder_paths[key]
                break
        
        # Strategy 2: Fuzzy/Partial Match
        if not folder_path:
            clean_ref = normalize_string(ref).replace(" ", "").replace("_", "").replace("-", "")
            
            # Find best candidate: 
            # Check if clean_ref is INSIDE folder name or visa versa
            candidates = []
            for item in folder_list:
                # Strong match: ref is mostly same as folder (ignoring suffixes like _seg)
                if clean_ref in item["clean"] or item["clean"] in clean_ref:
                     candidates.append(item)
            
            # Pick longest match (most specific)
            if candidates:
                # Heuristic: Pick the one with the shortest length difference
                candidates.sort(key=lambda x: abs(len(x["clean"]) - len(clean_ref)))
                folder_path = candidates[0]["full_path"]

        if folder_path:
            # Look for 'original.jpg' inside the folder
            original_img_path = os.path.join(folder_path, "original.jpg")
            if os.path.exists(original_img_path):
                try:
                    img = Image.open(original_img_path).convert("RGB")
                    # No resizing, just convert to array
                    img_array = np.array(img)
                    
                    X_list.append(img_array)
                    y_list.append(int(row["Estadio"]))
                    matched_info.append({
                        "ref_excel": ref,
                        "folder_path": folder_path,
                        "img_path": original_img_path,
                        "stage": int(row["Estadio"]),
                        "original_size": img.size
                    })
                except Exception as e:
                    print(f"Error loading original image {original_img_path}: {e}")
            else:
                 # Try to find any jpg if original.jpg doesn't exist? 
                 pass

    if len(X_list) == 0:
        print("Warning: No original data matched!")
        return [], np.array([]), []

    y = np.array(y_list)
    print(f"Loaded {len(X_list)} matched images from original data.")
    return X_list, y, matched_info



# Plots
def plot_pixel_intensity(images, labels, title="Pixel Intensity Distribution per Class"):
    """
    Plots the distribution of pixel intensities for each class in a single plot.
    """
    print(f"Calculating pixel intensities for: {title}...")
    flattened_pixels = []
    class_labels = []
    
    # Flatten images and associate with labels
    # We might need to downsample if there are too many pixels to avoid memory issues
    for img, label in zip(images, labels):
        # Image is (H, W, 3), flatten to (H*W*3,)
        pixels = img.flatten()
        
        # If image is float [0,1], keep as is. If int [0,255], normalize or keep.
        # Our utils return float [0,1] for classic.
        # Original data might be uint8 [0,255].
        
        # Randomly sample pixels to speed up plotting if needed (e.g. 10% of pixels)
        if len(pixels) > 10000: 
            pixels = np.random.choice(pixels, 10000, replace=False)
            
        flattened_pixels.extend(pixels)
        class_labels.extend([label] * len(pixels))

    data = pd.DataFrame({
        'Pixel Intensity': flattened_pixels,
        'Class': class_labels
    })
    
    plt.figure(figsize=(10, 6))
    sns.kdeplot(data=data, x='Pixel Intensity', hue='Class', common_norm=False, fill=True, palette="tab10")
    plt.title(title, fontsize=14)
    plt.xlabel("Intensity Value")
    plt.ylabel("Density")
    plt.grid(True, alpha=0.3)
    plt.show()
def split_dataset(X, y, batch_size=32, seed=42):
    """
    Split dataset into Train (70%), Validation (15%), and Test (15%) using Stratified Shuffle Split.
    Returns PyTorch DataLoaders.
    
    Args:
        X (np.ndarray): Images (N, H, W, 3) or (N, H, W). Values [0, 1].
        y (np.ndarray): Labels (N,).
        batch_size (int): Batch size for loaders.
        seed (int): Random seed for reproducibility.
        
    Returns:
        train_loader, val_loader, test_loader
    """
    print(f"Splitting dataset of {len(X)} images...")
    
    # 1. Split Test Set (15%)
    # n_splits=1, test_size=0.15
    split_test = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    
    # Indices for (Train+Val) and Test
    for train_val_idx, test_idx in split_test.split(X, y):
        X_train_val, X_test = X[train_val_idx], X[test_idx]
        y_train_val, y_test = y[train_val_idx], y[test_idx]
        
    # 2. Split Validation Set (15% of TOTAL, approx 17.6% of remaining)
    # Remaining is 85%. 15 / 85 ~= 0.17647
    test_size_val = 15 / 85 
    split_val = StratifiedShuffleSplit(n_splits=1, test_size=test_size_val, random_state=seed)
    
    for train_idx, val_idx in split_val.split(X_train_val, y_train_val):
        X_train, X_val = X_train_val[train_idx], X_train_val[val_idx]
        y_train, y_val = y_train_val[train_idx], y_train_val[val_idx]
        
    print(f"Train size: {len(X_train)} ({len(X_train)/len(X):.1%})")
    print(f"Val size:   {len(X_val)} ({len(X_val)/len(X):.1%})")
    print(f"Test size:  {len(X_test)} ({len(X_test)/len(X):.1%})")
    
    # helper to create loader
    def create_loader(images, labels, shuffle=False):
        # Convert to Tensor
        # Images: (N, H, W, 3) -> (N, 3, H, W) for PyTorch
        if images.ndim == 4 and images.shape[-1] == 3:
            images_tensor = torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2)
        else:
             # Handle grayscale if needed, assume (N, H, W) -> (N, 1, H, W)
             if images.ndim == 3:
                 images_tensor = torch.tensor(images, dtype=torch.float32).unsqueeze(1)
             else:
                 images_tensor = torch.tensor(images, dtype=torch.float32) # Already correct?
                 
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        
        dataset = TensorDataset(images_tensor, labels_tensor)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    train_loader = create_loader(X_train, y_train, shuffle=True)
    val_loader = create_loader(X_val, y_val, shuffle=False)
    test_loader = create_loader(X_test, y_test, shuffle=False)
    
    return train_loader, val_loader, test_loader

def compute_metrics(y_true, y_pred, y_probs=None):
    """
    Compute comprehensive metrics for binary classification.
    Class 1 (Advanced) is Positive. Class 0 (Non-Advanced) is Negative.
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted class labels.
        y_probs: Predicted probabilities for class 1 (optional, for AUC).
        
    Returns:
        dict: Dictionary of metrics.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0 # Recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision,
        'sensitivity': sensitivity, # Recall
        'specificity': specificity,
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
        'mcc': matthews_corrcoef(y_true, y_pred),
        'confusion_matrix': [[tn, fp], [fn, tp]]
    }
    
    if y_probs is not None:
        try:
            metrics['pr_auc'] = average_precision_score(y_true, y_probs)
            metrics['roc_auc'] = roc_auc_score(y_true, y_probs)
        except ValueError:
            metrics['pr_auc'] = 0.0
            metrics['roc_auc'] = 0.0
            
    return metrics

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    num_epochs=10,
    device=None,
    log_dir='runs/experiment',
    scheduler=None,
    patience=None,
    track_weight_histograms=False,
    histogram_bins=40,
    histogram_top_n=8,
):
    """
    Train model with TensorBoard logging and metric tracking.

    Args:
        patience (int | None): Early stopping patience — number of epochs without
            improvement in val F1 before stopping. None disables early stopping.
        track_weight_histograms (bool): If True, stores compact static weight
            histograms per epoch for later plotting outside TensorBoard.
        histogram_bins (int): Number of bins for each stored weight histogram.
        histogram_top_n (int): Number of trainable parameters tracked as
            histograms, ranked by update norm or L2 norm.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    print(f"Training on {device} for {num_epochs} epochs. TensorBoard: {log_dir}")
    writer = SummaryWriter(log_dir)
    model.to(device)
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_f1': [],
        'val_f1': [],
        'lr': [],
        'weight_stats': [],
        'gradient_stats': [],
        'weight_histograms': [],
    }
    start_time = time.time()
    previous_state = _snapshot_trainable_state(model)

    # Early stopping state
    best_val_f1      = -np.inf
    patience_counter = 0
    best_weights     = None   # in-memory snapshot of best model weights
    best_val_metrics = None
    
    for epoch in range(num_epochs):
        # --- TRAIN ---
        model.train()
        running_loss = 0.0
        all_train_preds = []
        all_train_labels = []
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Log Histograms of Gradients (checking for saturation/vanishing)
            if i == 0: # Log only first batch of epoch to save space
                history['gradient_stats'].append(collect_gradient_stats(model))
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        writer.add_histogram(f'gradients/{name}', param.grad, epoch)
                    writer.add_histogram(f'weights/{name}', param, epoch)
            
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
            _, preds = torch.max(outputs, 1)
            all_train_preds.extend(preds.cpu().numpy())
            all_train_labels.extend(labels.cpu().numpy())
            
        epoch_loss = running_loss / len(train_loader.dataset)
        train_f1 = f1_score(all_train_labels, all_train_preds, zero_division=0)
        
        history['train_loss'].append(epoch_loss)
        history['train_f1'].append(train_f1)
        current_weight_stats = collect_parameter_stats(model, previous_state=previous_state)
        history['weight_stats'].append(current_weight_stats)
        if track_weight_histograms:
            current_histograms = collect_weight_histograms(
                model,
                parameter_stats=current_weight_stats,
                bins=histogram_bins,
                top_n=histogram_top_n,
            )
            for item in current_histograms:
                item['epoch'] = epoch + 1
            history['weight_histograms'].append(current_histograms)
        previous_state = _snapshot_trainable_state(model)
        writer.add_scalar('Loss/train', epoch_loss, epoch)
        writer.add_scalar('F1/train', train_f1, epoch)
        
        # --- VAL ---
        model.eval()
        val_loss = 0.0
        all_val_preds = []
        all_val_labels = []
        all_val_probs = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                
                _, preds = torch.max(outputs, 1)
                probs = torch.softmax(outputs, dim=1)[:, 1] # Probability of Class 1
                
                all_val_preds.extend(preds.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())
                all_val_probs.extend(probs.cpu().numpy())
                
        val_loss = val_loss / len(val_loader.dataset)
        val_metrics = compute_metrics(all_val_labels, all_val_preds, all_val_probs)
        
        history['val_loss'].append(val_loss)
        history['val_f1'].append(val_metrics['f1_score'])

        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('F1/val', val_metrics['f1_score'], epoch)
        writer.add_scalar('Metric/Specificity_val', val_metrics['specificity'], epoch)
        writer.add_scalar('Metric/Sensitivity_val', val_metrics['sensitivity'], epoch)

        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {epoch_loss:.4f} F1: {train_f1:.4f} - Val Loss: {val_loss:.4f} F1: {val_metrics['f1_score']:.4f}")

        # --- EARLY STOPPING ---
        should_stop = False
        if patience is not None:
            current_f1 = val_metrics['f1_score']
            if current_f1 > best_val_f1:
                best_val_f1      = current_f1
                patience_counter = 0
                import copy
                best_weights = copy.deepcopy(model.state_dict())
                best_val_metrics = copy.deepcopy(val_metrics)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered at epoch {epoch+1} (patience={patience}). Best Val F1: {best_val_f1:.4f}")
                    should_stop = True

        # --- SCHEDULER STEP ---
        if scheduler:
            # Check if ReduceLROnPlateau (needs metrics) or others (no metrics)
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss) # Monitor Val Loss
            else:
                scheduler.step()

            # Log LR
            current_lr = optimizer.param_groups[0]['lr']
            writer.add_scalar('Learning_Rate', current_lr, epoch)
        else:
            current_lr = optimizer.param_groups[0]['lr']

        history['lr'].append(current_lr)

        if should_stop:
            break
        
    # Restore best weights if early stopping was used
    if patience is not None and best_weights is not None:
        model.load_state_dict(best_weights)
        print(f"Restored best model weights (Val F1: {best_val_f1:.4f})")
        if best_val_metrics is not None:
            val_metrics = best_val_metrics

    total_time = time.time() - start_time
    print(f"Training complete in {total_time//60:.0f}m {total_time%60:.0f}s")
    writer.close()

    # Return history and last (or best) val metrics
    return history, val_metrics

def evaluate_model(model, loader, device=None):
    """
    Run inference and return comprehensive metrics.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    start_time = time.time()
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    inference_time = time.time() - start_time
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics['runtime_seconds'] = inference_time
    
    return metrics


def collect_probs_and_labels(model, loader, device=None):
    """
    Collect positive-class probabilities and labels from a loader.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]

            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_labels), np.array(all_probs)


def _display_dataframe(df):
    """
    Display a dataframe nicely in notebooks and fall back to print elsewhere.
    """
    try:
        from IPython.display import display
        display(df)
    except Exception:
        print(df.to_string())


def evaluate_model_report(
    model,
    model_name,
    history,
    train_loader,
    val_loader,
    test_loader=None,
    device=None,
    include_test=False,
    cap_loss=False,
    activation_layers=None,
):
    """
    Run a complete model evaluation report for notebooks.

    Test evaluation is opt-in via include_test=True so the hold-out set can stay
    reserved until final model selection.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)

    print(f"\n{'=' * 90}")
    print(model_name)
    print(f"{'=' * 90}")

    plot_training_history(
        history,
        cap=cap_loss,
        title=f"{model_name} - historial de entrenamiento",
        show=True,
    )

    train_metrics = evaluate_model(model, train_loader, device=device)
    val_metrics = evaluate_model(model, val_loader, device=device)

    print_metrics_table(train_metrics, f"{model_name} - Entrenamiento")
    print_metrics_table(val_metrics, f"{model_name} - Validacion")

    metrics_rows = {
        'train': train_metrics,
        'validation': val_metrics,
    }

    test_metrics = None
    if include_test:
        if test_loader is None:
            raise ValueError("include_test=True but test_loader=None")

        test_metrics = evaluate_model(model, test_loader, device=device)
        print_metrics_table(test_metrics, f"{model_name} - Test")
        metrics_rows['test'] = test_metrics

    metrics_df = pd.DataFrame(metrics_rows).T
    display_cols = [
        'accuracy', 'precision', 'sensitivity', 'specificity',
        'f1_score', 'mcc', 'pr_auc', 'roc_auc',
    ]
    _display_dataframe(metrics_df[[c for c in display_cols if c in metrics_df.columns]])

    cm_metrics = test_metrics if include_test else val_metrics
    cm_title = 'test' if include_test else 'validacion'

    print(f"\nMatriz de confusion - {cm_title}")
    plot_confusion_matrix_heatmap(cm_metrics['confusion_matrix'])

    curve_loader = test_loader if include_test else val_loader
    curve_name = 'test' if include_test else 'validacion'
    y_true, y_probs = collect_probs_and_labels(model, curve_loader, device)

    plot_roc_curve(y_true, y_probs)
    plot_pr_curve(y_true, y_probs, title=f"{model_name} - curva PR en {curve_name}")

    if history and history.get('weight_stats'):
        plot_weight_evolution(history, top_n=6, metric='update_norm', show=True)

    if activation_layers:
        activations = capture_activations(
            model,
            curve_loader,
            layer_names=activation_layers,
            device=device,
            max_batches=1,
        )
        activation_summary = summarize_activations(activations)
        _display_dataframe(activation_summary)
        plot_activation_summary(activation_summary)

    return metrics_df

def plot_training_history(history, cap=False, title=None, save_path=None, show=True):
    """
    Plot publication-ready training curves.

    Compatible with older history dictionaries that only contain train_loss,
    val_loss, and val_f1.
    """
    train_loss = history.get('train_loss', [])
    val_loss = history.get('val_loss', [])
    train_f1 = history.get('train_f1', [])
    val_f1 = history.get('val_f1', [])
    learning_rates = history.get('lr', [])

    epochs = np.arange(1, len(train_loss) + 1)
    if len(epochs) == 0:
        raise ValueError("history['train_loss'] is empty; nothing to plot.")

    sns.set_theme(style='whitegrid', context='notebook')
    plt.rcParams.update({
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 8,
    })
    colors = {
        'train': '#2F5D8C',
        'val': '#C75B39',
        'gap': '#5B5F97',
        'lr': '#3B7A57',
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=150)
    fig.suptitle(title or 'Historial de entrenamiento', fontsize=13, fontweight='bold', y=0.98)

    ax = axes[0, 0]
    ax.plot(epochs, train_loss, label='Perdida train', color=colors['train'], linewidth=2.0)
    if len(val_loss) == len(epochs):
        ax.plot(epochs, val_loss, label='Perdida validacion', color=colors['val'], linewidth=2.0)
    ax.set_title('Perdida')
    ax.set_xlabel('Epoca')
    ax.set_ylabel('Loss')
    if cap:
        finite_losses = np.array([v for v in list(train_loss) + list(val_loss) if np.isfinite(v)])
        if finite_losses.size:
            upper = max(np.percentile(finite_losses, 90) * 1.25, max(train_loss) * 1.5)
            ax.set_ylim(bottom=0, top=upper)
    ax.legend(frameon=True)

    ax = axes[0, 1]
    if len(train_f1) == len(epochs):
        ax.plot(epochs, train_f1, label='F1 train', color=colors['train'], linewidth=2.0)
    if len(val_f1) == len(epochs):
        ax.plot(epochs, val_f1, label='F1 validacion', color=colors['val'], linewidth=2.0)
        best_epoch = int(np.argmax(val_f1) + 1)
        best_value = float(np.max(val_f1))
        ax.scatter(best_epoch, best_value, color=colors['val'], s=42, zorder=3)
        ax.annotate(
            f'Mejor F1 val: {best_value:.3f}',
            xy=(best_epoch, best_value),
            xytext=(8, 8),
            textcoords='offset points',
            fontsize=8,
        )
    ax.set_title('F1-score')
    ax.set_xlabel('Epoca')
    ax.set_ylabel('F1')
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=True)

    ax = axes[1, 0]
    if len(train_f1) == len(epochs) and len(val_f1) == len(epochs):
        gap = np.array(train_f1) - np.array(val_f1)
        ax.axhline(0, color='#444444', linewidth=1.2, linestyle='--')
        ax.plot(epochs, gap, label='F1 train - F1 validacion', color=colors['gap'], linewidth=2.0)
        ax.fill_between(epochs, 0, gap, color=colors['gap'], alpha=0.15)
        ax.set_ylabel('Brecha F1')
        ax.legend(frameon=True)
    else:
        ax.text(
            0.5, 0.5,
            'F1 de train no disponible\npara este historial',
            ha='center',
            va='center',
            transform=ax.transAxes,
            fontsize=9,
        )
        ax.set_yticks([])
    ax.set_title('Brecha de generalizacion')
    ax.set_xlabel('Epoca')

    ax = axes[1, 1]
    if len(learning_rates) == len(epochs):
        ax.plot(epochs, learning_rates, label='Learning rate', color=colors['lr'], linewidth=2.0)
        ax.set_yscale('log')
        ax.set_title('Tasa de aprendizaje')
        ax.set_xlabel('Epoca')
        ax.set_ylabel('LR')
        ax.legend(frameon=True)
    else:
        final_train_loss = train_loss[-1]
        final_val_loss = val_loss[-1] if len(val_loss) == len(epochs) else np.nan
        final_val_f1 = val_f1[-1] if len(val_f1) == len(epochs) else np.nan
        lines = [
            f'Epocas: {len(epochs)}',
            f'Perdida train final: {final_train_loss:.3f}',
            f'Perdida val final: {final_val_loss:.3f}' if np.isfinite(final_val_loss) else 'Perdida val final: n/a',
            f'F1 val final: {final_val_f1:.3f}' if np.isfinite(final_val_f1) else 'F1 val final: n/a',
        ]
        ax.text(0.08, 0.78, '\n'.join(lines), transform=ax.transAxes, fontsize=9, va='top')
        ax.set_title('Resumen')
        ax.set_xticks([])
        ax.set_yticks([])

    for axis in axes.ravel():
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    return fig


def _history_stats_to_dataframe(history, key='weight_stats'):
    rows = []
    for epoch_idx, epoch_rows in enumerate(history.get(key, []), start=1):
        for row in epoch_rows:
            item = dict(row)
            item['epoch'] = epoch_idx
            rows.append(item)
    return pd.DataFrame(rows)


def plot_weight_evolution(history, top_n=6, mode='static', metric='update_norm', show=True):
    """
    Plot trainable weight evolution from diagnostics stored in history.

    The default metric is update_norm because update_ratio can be dominated by
    parameters whose previous norm is close to zero.
    """
    df = _history_stats_to_dataframe(history, key='weight_stats')
    if df.empty:
        raise ValueError("history does not contain weight_stats. Train again with the updated train_model.")
    if metric not in df.columns:
        raise ValueError(f"Unknown metric '{metric}'. Available columns: {list(df.columns)}")

    df = df.replace([np.inf, -np.inf], np.nan)
    metric_label = _metric_label(metric)
    ranking = (
        df.groupby('name')[metric]
        .max()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    plot_df = df[df['name'].isin(ranking)].copy()
    plot_df['label'] = plot_df['name'].map(_pretty_parameter_name)

    if mode == 'interactive':
        import plotly.express as px
        fig = px.line_3d(
            plot_df,
            x='epoch',
            y='label',
            z=metric,
            color='label',
            title=f'Evolucion de pesos ({metric_label})',
            labels={'epoch': 'Epoca', 'label': 'Parametro', metric: metric_label},
        )
        if show:
            fig.show()
        return fig

    if mode != 'static':
        raise ValueError("mode must be 'static' or 'interactive'")

    sns.set_theme(style='whitegrid', context='notebook')
    fig, (ax, ax_rank) = plt.subplots(
        1, 2,
        figsize=(11, 5.2),
        dpi=150,
        gridspec_kw={'width_ratios': [2.4, 1.15], 'wspace': 0.18},
    )
    sns.lineplot(
        data=plot_df,
        x='epoch',
        y=metric,
        hue='label',
        marker='o',
        linewidth=1.8,
        markersize=4,
        legend=False,
        ax=ax,
    )
    ax.set_title(f'Evolucion de pesos: {metric_label}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Epoca', fontsize=10)
    ax.set_ylabel(metric_label, fontsize=10)
    ax.tick_params(axis='both', labelsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    rank_df = (
        plot_df.groupby('label', as_index=False)[metric]
        .max()
        .sort_values(metric, ascending=True)
    )
    sns.barplot(
        data=rank_df,
        x=metric,
        y='label',
        color='#6BAED6',
        ax=ax_rank,
    )
    ax_rank.set_title('Mayor cambio', fontsize=10, fontweight='bold')
    ax_rank.set_xlabel(metric_label, fontsize=9)
    ax_rank.set_ylabel('')
    ax_rank.tick_params(axis='x', labelsize=8)
    ax_rank.tick_params(axis='y', labelsize=8)
    ax_rank.spines['top'].set_visible(False)
    ax_rank.spines['right'].set_visible(False)
    fig.subplots_adjust(bottom=0.14, left=0.08, right=0.98, top=0.88)
    if show:
        plt.show()
    return fig


def _flatten_weight_histograms(history):
    rows = []
    for epoch_idx, epoch_rows in enumerate(history.get('weight_histograms', []), start=1):
        for row in epoch_rows:
            item = dict(row)
            item['epoch'] = int(item.get('epoch', epoch_idx))
            rows.append(item)
    return rows


def _default_histogram_epochs(available_epochs, max_epochs=4):
    if len(available_epochs) <= max_epochs:
        return available_epochs
    indices = np.linspace(0, len(available_epochs) - 1, max_epochs).round().astype(int)
    return [available_epochs[i] for i in sorted(set(indices))]


def plot_weight_histograms(history, top_n=6, epochs=None, save_path=None, show=True):
    """
    Plot static histograms of selected trainable weights across epochs.

    Requires training with track_weight_histograms=True in train_model.
    """
    rows = _flatten_weight_histograms(history)
    if not rows:
        raise ValueError(
            "history does not contain weight_histograms. Train with "
            "track_weight_histograms=True to create this plot."
        )

    available_epochs = sorted({row['epoch'] for row in rows})
    if epochs is None:
        selected_epochs = _default_histogram_epochs(available_epochs)
    else:
        selected_epochs = [int(epoch) for epoch in epochs if int(epoch) in available_epochs]
        if not selected_epochs:
            raise ValueError(f"No requested epochs were found. Available epochs: {available_epochs}")

    latest_epoch = max(selected_epochs)
    latest_rows = [row for row in rows if row['epoch'] == latest_epoch]
    ranked_names = [
        row['name']
        for row in sorted(
            latest_rows,
            key=lambda item: (
                np.nan_to_num(item.get('update_norm', np.nan), nan=-np.inf),
                item.get('l2_norm', 0.0),
            ),
            reverse=True,
        )[:top_n]
    ]

    if not ranked_names:
        raise ValueError("No histogram rows available for the selected epochs.")

    sns.set_theme(style='whitegrid', context='notebook')
    fig_height = max(3.2, 1.75 * len(ranked_names))
    fig, axes = plt.subplots(len(ranked_names), 1, figsize=(9.2, fig_height), dpi=150, sharex=False)
    if len(ranked_names) == 1:
        axes = [axes]

    palette = sns.color_palette('deep', n_colors=len(selected_epochs))
    for ax, name in zip(axes, ranked_names):
        param_rows = [
            row for row in rows
            if row['name'] == name and row['epoch'] in selected_epochs
        ]
        param_rows = sorted(param_rows, key=lambda item: item['epoch'])
        label = param_rows[-1].get('label', _pretty_parameter_name(name)) if param_rows else _pretty_parameter_name(name)

        for color, row in zip(palette, param_rows):
            counts = np.asarray(row['counts'], dtype=float)
            edges = np.asarray(row['bin_edges'], dtype=float)
            if counts.size == 0 or edges.size != counts.size + 1:
                continue
            density = counts / max(counts.sum(), 1.0)
            centers = (edges[:-1] + edges[1:]) / 2
            ax.plot(
                centers,
                density,
                linewidth=1.6,
                color=color,
                label=f"Epoca {row['epoch']}",
            )

        ax.set_title(label, fontsize=9.5, fontweight='bold', loc='left')
        ax.set_ylabel('Frecuencia relativa', fontsize=8.5)
        ax.tick_params(axis='both', labelsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[-1].set_xlabel('Valor del peso', fontsize=9)
    axes[0].legend(
        loc='upper right',
        fontsize=7.5,
        frameon=True,
        ncol=min(2, len(selected_epochs)),
    )
    fig.suptitle('Histogramas de pesos durante el entrenamiento', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_figure_if_requested(fig, save_path)
    if show:
        plt.show()
    return fig


def plot_weight_evolution_3d(history, metric='update_norm', top_n=6, save_path=None, show=True):
    """
    Plot a static 3D view of weight evolution suitable for image export.
    """
    df = _history_stats_to_dataframe(history, key='weight_stats')
    if df.empty:
        raise ValueError("history does not contain weight_stats. Train again with the updated train_model.")
    if metric not in df.columns:
        raise ValueError(f"Unknown metric '{metric}'. Available columns: {list(df.columns)}")

    df = df.replace([np.inf, -np.inf], np.nan)
    ranking = (
        df.groupby('name')[metric]
        .max()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )
    plot_df = df[df['name'].isin(ranking)].copy()
    if plot_df.empty:
        raise ValueError("No weight rows available for the requested metric.")

    labels = [_pretty_parameter_name(name) for name in ranking]
    label_positions = {name: idx for idx, name in enumerate(ranking)}
    metric_label = _metric_label(metric)

    sns.set_theme(style='whitegrid', context='notebook')
    fig = plt.figure(figsize=(9.5, 6.0), dpi=150)
    ax = fig.add_subplot(111, projection='3d')
    colors = sns.color_palette('deep', n_colors=len(ranking))

    for color, name in zip(colors, ranking):
        group = plot_df[plot_df['name'] == name].sort_values('epoch')
        x = group['epoch'].to_numpy(dtype=float)
        y = np.full_like(x, label_positions[name], dtype=float)
        z = group[metric].fillna(0.0).to_numpy(dtype=float)
        ax.plot(x, y, z, marker='o', markersize=3.2, linewidth=1.6, color=color)

    ax.set_title(f'Evolucion 3D de pesos: {metric_label}', fontsize=12, fontweight='bold', pad=16)
    ax.set_xlabel('Epoca', fontsize=9, labelpad=8)
    ax.set_ylabel('Parametro', fontsize=9, labelpad=12)
    ax.set_zlabel(metric_label, fontsize=9, labelpad=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.tick_params(axis='x', labelsize=8)
    ax.tick_params(axis='z', labelsize=8)
    ax.view_init(elev=24, azim=-58)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.08)
    _save_figure_if_requested(fig, save_path)
    if show:
        plt.show()
    return fig


def _resolve_module(model, layer_name):
    modules = dict(model.named_modules())
    if layer_name not in modules:
        examples = ', '.join(list(modules.keys())[:20])
        raise KeyError(f"Layer '{layer_name}' not found. Examples of available layers: {examples}")
    return modules[layer_name]


def get_densenet_diagnostic_layers(unfreeze_blocks, mode='common'):
    """
    Suggest DenseNet layers for activation diagnostics.

    mode='common' returns a compact set comparable across 0, 1, and 2 unfrozen
    block experiments. mode='auto' adds denseblock3/transition3 when two or
    more DenseNet blocks are unfrozen. mode='gradcam' returns the default target
    layer for Grad-CAM.
    """
    try:
        n_blocks = int(unfreeze_blocks)
    except (TypeError, ValueError):
        n_blocks = 0

    gradcam_layer = 'densenet.features.denseblock4'
    common_layers = ['densenet.features.denseblock4']
    extended_layers = [
        'densenet.features.denseblock3',
        'densenet.features.transition3',
        'densenet.features.denseblock4',
    ]

    if mode == 'gradcam':
        return gradcam_layer
    if mode == 'extended':
        return extended_layers
    if mode == 'auto':
        return extended_layers if n_blocks >= 2 else common_layers
    if mode == 'common':
        return common_layers
    raise ValueError("mode must be 'common', 'extended', 'auto', or 'gradcam'")


def _prepare_single_image_tensor(image, device=None):
    """
    Normalize image input shape for diagnostics without changing model semantics.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from_numpy_integer = False
    if torch.is_tensor(image):
        tensor = image.detach().clone().float()
    else:
        array = np.asarray(image)
        from_numpy_integer = np.issubdtype(array.dtype, np.integer)
        tensor = torch.from_numpy(array).float()

    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 3:
        if tensor.shape[-1] in (1, 3, 4) and tensor.shape[0] not in (1, 3, 4):
            tensor = tensor.permute(2, 0, 1)
        elif tensor.shape[-1] in (1, 3, 4) and tensor.shape[0] in (1, 3, 4):
            # Ambiguous but HWC is the common format for numpy images.
            if not torch.is_tensor(image):
                tensor = tensor.permute(2, 0, 1)
    else:
        raise ValueError("image must be a single image with shape CHW, HWC, BCHW, or BHWC.")

    if from_numpy_integer:
        tensor = tensor / 255.0

    display_tensor = tensor.detach().cpu()
    if display_tensor.shape[0] == 1:
        display_image = display_tensor[0].numpy()
        display_image = np.stack([display_image] * 3, axis=-1)
    else:
        display_image = display_tensor[:3].permute(1, 2, 0).numpy()

    finite = np.isfinite(display_image)
    if finite.any():
        valid = display_image[finite]
        if valid.min() < 0 or valid.max() > 1:
            display_image = (display_image - valid.min()) / (valid.max() - valid.min() + 1e-12)
    display_image = np.clip(display_image, 0, 1)

    return tensor.unsqueeze(0).to(device), display_image


def _capture_activations_from_tensor(model, input_tensor, layer_names):
    activations = {name: None for name in layer_names}
    hooks = []

    def make_hook(name):
        def hook(_module, _inputs, output):
            if torch.is_tensor(output):
                activations[name] = output.detach().cpu()
            elif isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
                activations[name] = output[0].detach().cpu()
        return hook

    for layer_name in layer_names:
        hooks.append(_resolve_module(model, layer_name).register_forward_hook(make_hook(layer_name)))

    try:
        with torch.no_grad():
            model(input_tensor)
    finally:
        for hook in hooks:
            hook.remove()

    return activations


def _activation_to_map(activation, max_channels=12):
    if activation is None or activation.numel() == 0:
        return None
    tensor = activation.float()
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim != 3:
        return None

    channel_count = tensor.shape[0]
    selected_count = min(max_channels, channel_count)
    if selected_count < channel_count:
        scores = tensor.abs().flatten(1).mean(dim=1)
        selected = torch.topk(scores, k=selected_count).indices
        tensor = tensor[selected]

    activation_map = tensor.mean(dim=0).numpy()
    activation_map = activation_map - np.nanmin(activation_map)
    activation_map = activation_map / (np.nanmax(activation_map) + 1e-12)
    return activation_map


def plot_activation_maps(
    model,
    image,
    layer_names,
    device=None,
    max_channels=12,
    save_path=None,
    show=True,
):
    """
    Plot spatial activation summaries for selected layers on a single image.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(layer_names, str):
        layer_names = [layer_names]

    model.to(device)
    model.eval()
    input_tensor, display_image = _prepare_single_image_tensor(image, device=device)
    activations = _capture_activations_from_tensor(model, input_tensor, layer_names)

    maps = []
    for layer_name in layer_names:
        activation_map = _activation_to_map(activations.get(layer_name), max_channels=max_channels)
        if activation_map is not None:
            maps.append((layer_name, activation_map))

    if not maps:
        raise ValueError("No spatial activations were captured for the selected layers.")

    sns.set_theme(style='whitegrid', context='notebook')
    n_cols = len(maps) + 1
    fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 3.4), dpi=150)
    if n_cols == 1:
        axes = [axes]

    axes[0].imshow(display_image)
    axes[0].set_title('Imagen de entrada', fontsize=9.5, fontweight='bold')
    axes[0].axis('off')

    for ax, (layer_name, activation_map) in zip(axes[1:], maps):
        im = ax.imshow(activation_map, cmap='magma')
        ax.set_title(_pretty_parameter_name(layer_name), fontsize=9.5, fontweight='bold')
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle('Mapas de activacion', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_figure_if_requested(fig, save_path)
    if show:
        plt.show()
    return fig


def _default_gradcam_layer(model):
    modules = dict(model.named_modules())
    preferred_layers = [
        'densenet.features.denseblock4',
        'features.denseblock4',
        'block3',
        'block2',
        'block1',
    ]
    for layer_name in preferred_layers:
        if layer_name in modules:
            return layer_name

    for name, module in reversed(list(model.named_modules())):
        if isinstance(module, torch.nn.Conv2d):
            return name

    raise ValueError("Could not infer a convolutional layer for Grad-CAM.")


def _resize_heatmap(heatmap, shape_hw):
    target_h, target_w = shape_hw
    return cv2.resize(heatmap, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def plot_gradcam(
    model,
    image,
    target_layer=None,
    class_idx=1,
    device=None,
    alpha=0.45,
    save_path=None,
    show=True,
):
    """
    Plot Grad-CAM for one image and one target class.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()
    if target_layer is None:
        target_layer = _default_gradcam_layer(model)

    input_tensor, display_image = _prepare_single_image_tensor(image, device=device)
    activations = {}
    gradients = {}
    module = _resolve_module(model, target_layer)

    def forward_hook(_module, _inputs, output):
        if torch.is_tensor(output):
            activations['value'] = output
        elif isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
            activations['value'] = output[0]

    def backward_hook(_module, _grad_inputs, grad_outputs):
        if grad_outputs and torch.is_tensor(grad_outputs[0]):
            gradients['value'] = grad_outputs[0]

    forward_handle = module.register_forward_hook(forward_hook)
    backward_handle = module.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        outputs = model(input_tensor)
        if outputs.ndim == 1:
            outputs = outputs.unsqueeze(0)
        if class_idx is None:
            class_idx = int(outputs.argmax(dim=1).item())
        class_idx = int(np.clip(class_idx, 0, outputs.shape[1] - 1))
        score = outputs[:, class_idx].sum()
        score.backward()
    finally:
        forward_handle.remove()
        backward_handle.remove()

    if 'value' not in activations or 'value' not in gradients:
        raise ValueError(f"Grad-CAM data could not be captured for layer '{target_layer}'.")

    activation = activations['value'].detach()
    gradient = gradients['value'].detach()
    if activation.ndim != 4 or gradient.ndim != 4:
        raise ValueError("Grad-CAM requires a spatial activation tensor with shape BCHW.")

    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=1))[0].cpu().numpy()
    cam = cam - np.nanmin(cam)
    cam = cam / (np.nanmax(cam) + 1e-12)
    cam = _resize_heatmap(cam, display_image.shape[:2])

    heatmap_uint8 = np.uint8(255 * np.clip(cam, 0, 1))
    heatmap_rgb = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = np.clip((1 - alpha) * display_image + alpha * heatmap_rgb, 0, 1)

    sns.set_theme(style='whitegrid', context='notebook')
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=150)
    axes[0].imshow(display_image)
    axes[0].set_title('Imagen de entrada', fontsize=9.5, fontweight='bold')
    axes[1].imshow(cam, cmap='jet')
    axes[1].set_title('Mapa Grad-CAM', fontsize=9.5, fontweight='bold')
    axes[2].imshow(overlay)
    axes[2].set_title(f'Superposicion clase {class_idx}', fontsize=9.5, fontweight='bold')
    for ax in axes:
        ax.axis('off')
    fig.suptitle(f'Grad-CAM - {_pretty_parameter_name(target_layer)}', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save_figure_if_requested(fig, save_path)
    if show:
        plt.show()
    return fig


def _safe_filename(text):
    clean = normalize_string(text).replace(' ', '_')
    return ''.join(ch for ch in clean if ch.isalnum() or ch in ('_', '-')).strip('_') or 'modelo'


def plot_model_diagnostics(
    model,
    history,
    sample_image,
    model_name,
    unfreeze_blocks,
    device=None,
    class_idx=1,
    save_dir=None,
    show=True,
    activation_layers=None,
    target_layer=None,
):
    """
    Create the main diagnostic figures for a trained model.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    base_name = _safe_filename(model_name)

    def path_for(suffix):
        if not save_dir:
            return None
        return os.path.join(save_dir, f"{base_name}_{suffix}.png")

    figures = {}

    if history and history.get('weight_histograms'):
        figures['weight_histograms'] = plot_weight_histograms(
            history,
            top_n=6,
            save_path=path_for('histogramas_pesos'),
            show=show,
        )

    if history and history.get('weight_stats'):
        figures['weight_evolution_3d'] = plot_weight_evolution_3d(
            history,
            metric='update_norm',
            top_n=6,
            save_path=path_for('evolucion_pesos_3d'),
            show=show,
        )

    modules = dict(model.named_modules())
    if activation_layers is None:
        activation_layers = get_densenet_diagnostic_layers(unfreeze_blocks, mode='auto')
    activation_layers = [layer for layer in activation_layers if layer in modules]
    if activation_layers:
        figures['activation_maps'] = plot_activation_maps(
            model,
            sample_image,
            layer_names=activation_layers,
            device=device,
            save_path=path_for('mapas_activacion'),
            show=show,
        )

    if target_layer is None:
        suggested_target = get_densenet_diagnostic_layers(unfreeze_blocks, mode='gradcam')
        target_layer = suggested_target if suggested_target in modules else None
    if target_layer is None or target_layer not in modules:
        target_layer = _default_gradcam_layer(model)
    figures['gradcam'] = plot_gradcam(
        model,
        sample_image,
        target_layer=target_layer,
        class_idx=class_idx,
        device=device,
        save_path=path_for('gradcam'),
        show=show,
    )

    figures['activation_layers'] = activation_layers
    figures['gradcam_layer'] = target_layer
    return figures


def capture_activations(model, loader, layer_names, device=None, max_batches=1):
    """
    Capture activations for selected layers using forward hooks.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()
    activations = {name: [] for name in layer_names}
    hooks = []

    def make_hook(name):
        def hook(_module, _inputs, output):
            if torch.is_tensor(output):
                activations[name].append(output.detach().cpu())
            elif isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
                activations[name].append(output[0].detach().cpu())
        return hook

    for layer_name in layer_names:
        hooks.append(_resolve_module(model, layer_name).register_forward_hook(make_hook(layer_name)))

    try:
        with torch.no_grad():
            for batch_idx, (images, _labels) in enumerate(loader):
                if batch_idx >= max_batches:
                    break
                model(images.to(device))
    finally:
        for hook in hooks:
            hook.remove()

    return {
        name: torch.cat(chunks, dim=0) if chunks else torch.empty(0)
        for name, chunks in activations.items()
    }


def summarize_activations(activations, zero_threshold=1e-8):
    """
    Summarize captured activations by layer.
    """
    rows = []
    for name, tensor in activations.items():
        if tensor.numel() == 0:
            rows.append({
                'layer': name,
                'shape': tuple(tensor.shape),
                'mean': np.nan,
                'std': np.nan,
                'abs_max': np.nan,
                'l2_norm': np.nan,
                'sparsity': np.nan,
            })
            continue

        values = tensor.float().reshape(-1)
        rows.append({
            'layer': name,
            'shape': tuple(tensor.shape),
            'mean': float(values.mean().item()),
            'std': float(values.std(unbiased=False).item()) if values.numel() > 1 else 0.0,
            'abs_max': float(values.abs().max().item()),
            'l2_norm': float(torch.linalg.vector_norm(values).item()),
            'sparsity': float((values.abs() <= zero_threshold).float().mean().item()),
        })
    return pd.DataFrame(rows)


def plot_activation_summary(summary, show=True):
    """
    Plot a compact heatmap for activation diagnostics.
    """
    if not isinstance(summary, pd.DataFrame):
        summary = pd.DataFrame(summary)
    if summary.empty:
        raise ValueError('activation summary is empty.')

    metrics = ['mean', 'std', 'abs_max', 'l2_norm', 'sparsity']
    available = [col for col in metrics if col in summary.columns]
    plot_df = summary.set_index('layer')[available].astype(float)

    metric_names = {
        'mean': 'Media',
        'std': 'Desv. tipica',
        'abs_max': 'Max. absoluto',
        'l2_norm': 'Norma L2',
        'sparsity': 'Sparsity',
    }
    plot_df = plot_df.rename(index=_pretty_parameter_name, columns=metric_names)

    sns.set_theme(style='whitegrid', context='notebook')
    fig, ax = plt.subplots(figsize=(9, max(3.6, 0.55 * len(plot_df))), dpi=150)
    sns.heatmap(plot_df, annot=True, fmt='.3g', cmap='viridis', ax=ax)
    ax.set_title('Resumen de activaciones por capa', fontsize=12, fontweight='bold')
    ax.set_xlabel('Metrica', fontsize=10)
    ax.set_ylabel('Capa', fontsize=10)
    ax.tick_params(axis='both', labelsize=8)
    fig.tight_layout()
    if show:
        plt.show()
    return fig

def plot_confusion_matrix_heatmap(cm, classes=['No avanzado', 'Avanzado']):
    """
    Plot Confusion Matrix as a Heatmap.
    """
    sns.set_theme(style='whitegrid', context='notebook')
    plt.figure(figsize=(5.4, 4.6), dpi=150)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('Etiqueta real', fontsize=10)
    plt.xlabel('Prediccion', fontsize=10)
    plt.title('Matriz de confusion', fontsize=12, fontweight='bold')
    plt.show()

def plot_roc_curve(y_true, y_probs):
    """
    Plot the Receiver Operating Characteristic (ROC) curve.
    
    Args:
        y_true: Ground truth binary labels.
        y_probs: Predicted probabilities for the positive class.
    """
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    sns.set_theme(style='whitegrid', context='notebook')
    plt.figure(figsize=(6.4, 5.2), dpi=150)
    plt.plot(fpr, tpr, color='#C75B39', lw=2, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0, 1], [0, 1], color='#444444', lw=1.5, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tasa de falsos positivos', fontsize=10)
    plt.ylabel('Tasa de verdaderos positivos / Sensibilidad', fontsize=10)
    plt.title('Curva ROC', fontsize=12, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_pr_curve(y_true, y_probs, title="Curva Precision-Recall"):
    """
    Plot the Precision-Recall curve for the positive class.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    ap = average_precision_score(y_true, y_probs)

    sns.set_theme(style='whitegrid', context='notebook')
    plt.figure(figsize=(6.4, 5.2), dpi=150)
    plt.plot(recall, precision, linewidth=2, color='#2F5D8C', label=f"AP = {ap:.3f}")
    plt.xlabel("Recall / Sensibilidad", fontsize=10)
    plt.ylabel("Precision", fontsize=10)
    plt.title(title, fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def print_metrics_table(metrics, dataset_name="Test"):
    """
    Print metrics in a table format.
    """
    df = pd.DataFrame([metrics])
    # Reorder columns for readability
    cols = ['accuracy', 'precision', 'sensitivity', 'specificity', 'f1_score', 'mcc', 'pr_auc', 'roc_auc', 'runtime_seconds']
    # Filter only keys that exist
    cols = [c for c in cols if c in df.columns]
    
    print(f"\n--- {dataset_name} Metrics ---")
    print(df[cols].T.to_string(header=False))

def check_balance(loaders_dict):
    """
    Print class distribution for a dictionary of loaders.
    Args:
        loaders_dict: dict {'Name': loader, ...}
    """
    print(f"\n{'Dataset':<15} {'Class 0 (Non-Adv)':<20} {'Class 1 (Adv)':<20} {'Total':<10}")
    print("-" * 65)
    
    for name, loader in loaders_dict.items():
        # Extract labels from TensorDataset
        labels = loader.dataset.tensors[1].numpy()
        unique, counts = np.unique(labels, return_counts=True)
        counts_dict = dict(zip(unique, counts))
        
        c0 = counts_dict.get(0, 0)
        c1 = counts_dict.get(1, 0)
        total = c0 + c1
        
        p0 = f"{c0} ({c0/total:.1%})"
        p1 = f"{c1} ({c1/total:.1%})"
        
        print(f"{name:<15} {p0:<20} {p1:<20} {total:<10}")
    print("-" * 65)
