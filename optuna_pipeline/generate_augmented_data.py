"""
generate_augmented_data.py
--------------------------
Generate fixed (deterministic) augmented images for the dev set (X_dev) only.

Run ONCE from the project root before launching classic_aug_optimizer.py:
    python optuna_pipeline/generate_augmented_data.py

Produces:
    augmented_ims/
        aug_<orig_idx>_flip.npy      -- horizontal flip
        aug_<orig_idx>_rot10.npy     -- 10-degree clockwise rotation
        aug_<orig_idx>_bc.npy        -- brightness x1.2 + contrast x1.2
        manifest.csv                 -- maps orig_idx -> file path + label

Indices in the manifest refer to positions within X_dev (0 to len(X_dev)-1),
which is the 85% split used by the K-Fold optimizers. The same seed (42) is
used here so the split is identical to what the optimizer uses.
"""

import os
import sys
import csv
import numpy as np
import cv2
from PIL import Image, ImageEnhance
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from parteclasica.utils import load_classic_data

# ---------------------------------------------------------------------------
# Augmentation functions
# All inputs/outputs are float32 numpy arrays with shape (H, W, 3) in [0, 1].
# ---------------------------------------------------------------------------

def aug_horizontal_flip(img: np.ndarray) -> np.ndarray:
    """Flip image along the vertical axis (left-right)."""
    return img[:, ::-1, :].copy()


def aug_rotate10(img: np.ndarray) -> np.ndarray:
    """Rotate image 10 degrees clockwise. Border pixels are reflected."""
    img_uint8 = (img * 255).clip(0, 255).astype(np.uint8)
    h, w = img_uint8.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -10, 1.0)  # negative = clockwise
    rotated = cv2.warpAffine(img_uint8, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return rotated.astype(np.float32) / 255.0


def aug_brightness_contrast(img: np.ndarray) -> np.ndarray:
    """Increase brightness x1.2 and contrast x1.2 via PIL ImageEnhance."""
    pil_img = Image.fromarray((img * 255).clip(0, 255).astype(np.uint8))
    pil_img = ImageEnhance.Brightness(pil_img).enhance(1.2)
    pil_img = ImageEnhance.Contrast(pil_img).enhance(1.2)
    return np.array(pil_img).astype(np.float32) / 255.0


AUGMENTATIONS = {
    'flip': aug_horizontal_flip,
    'rot10': aug_rotate10,
    'bc': aug_brightness_contrast,
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate(output_dir: str = 'augmented_ims',
             img_dir: str = 'parteclasica/classicdata_RGB',
             excel_path: str = '../../Datos/Casos_cancer_red_241104_anon.xlsx',
             target_size: int = 128,
             seed: int = 42):

    # Fallback path for local development
    if not os.path.exists(excel_path):
        excel_path = (
            #'/Users/user/Documents/Joana/UNI/2025-2026/proj/qcnn'
            '~/joana/servidor/Datos/Casos_cancer_red_241104_anon.xlsx'
        )

    # 1. Load full dataset
    print('Loading dataset...')
    X, y, _ = load_classic_data(img_dir, excel_path, target_size=target_size)

    # 2. Outer test split — MUST match the optimizer's split exactly (same seed)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    for dev_idx, test_idx in sss.split(X, y):
        X_dev = X[dev_idx]
        y_dev = y[dev_idx]

    print(f'Dev set size: {len(X_dev)} images  |  Test hold-out: {len(test_idx)} images')

    # 3. Create output directory
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, 'manifest.csv')

    # 4. Generate augmentations
    rows = []
    skipped = 0
    generated = 0

    for orig_idx, (img, label) in enumerate(zip(X_dev, y_dev)):
        for aug_name, aug_fn in AUGMENTATIONS.items():
            fname = f'aug_{orig_idx}_{aug_name}.npy'
            fpath = os.path.join(output_dir, fname)

            if os.path.exists(fpath):
                skipped += 1
            else:
                aug_img = aug_fn(img)
                np.save(fpath, aug_img)
                generated += 1

            rows.append({
                'orig_idx': orig_idx,
                'aug_type': aug_name,
                'file_path': fpath,
                'label': int(label),
            })

    # 5. Write manifest
    with open(manifest_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['orig_idx', 'aug_type', 'file_path', 'label'])
        writer.writeheader()
        writer.writerows(rows)

    print(f'Done. Generated: {generated}  |  Already existed (skipped): {skipped}')
    print(f'Manifest written to: {manifest_path}  ({len(rows)} rows)')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Generate augmented images for X_dev only.')
    parser.add_argument('--output_dir', default='augmented_ims',
                        help='Directory to save augmented .npy files and manifest.csv')
    parser.add_argument('--img_dir', default='parteclasica/classicdata_RGB')
    parser.add_argument('--excel_path', default='../../Datos/Casos_cancer_red_241104_anon.xlsx')
    parser.add_argument('--target_size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42,
                        help='Must match the seed used by the optimizers (default: 42)')
    args = parser.parse_args()

    generate(
        output_dir=args.output_dir,
        img_dir=args.img_dir,
        excel_path=args.excel_path,
        target_size=args.target_size,
        seed=args.seed,
    )
