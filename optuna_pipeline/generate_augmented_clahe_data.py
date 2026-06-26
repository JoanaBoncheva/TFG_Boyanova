"""
generate_augmented_clahe_data.py
---------------------------------
Generate fixed (deterministic) augmented images from CLAHE-preprocessed data.

Run ONCE from the project root before launching densenet_clahe_classic_optimizer.py:
    python optuna_pipeline/generate_augmented_clahe_data.py

Augmentations (CLAHE-compatible only — purely geometric or structure-safe):
  - flip      : horizontal flip
  - rot10     : 10-degree clockwise rotation
  - translate : small random pixel shift (5%)
  - zoom      : slight crop + resize (zoom-in to 90%)

Excluded:
  - Vertical flip       : anatomically invalid for oral lesions
  - Brightness/contrast : would undo/conflict with CLAHE luminance enhancement
  - ColorJitter         : same reason

Produces:
    augmented_ims_clahe/
        aug_<orig_idx>_flip.npy
        aug_<orig_idx>_rot10.npy
        manifest.csv               -- maps orig_idx -> file path + label

Indices refer to positions within X_dev (0 to len(X_dev)-1), using the same
85/15 split with seed=42 as all other optimizers.
"""

import os
import sys
import csv
import numpy as np
import cv2
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from parteclasica.utils import load_classic_data, apply_clahe

# ---------------------------------------------------------------------------
# Augmentation functions (CLAHE-safe only)
# Inputs/outputs: float32 numpy (H, W, 3) in [0, 1]
# ---------------------------------------------------------------------------

def aug_horizontal_flip(img: np.ndarray) -> np.ndarray:
    """Flip image along the vertical axis (left-right). Purely geometric."""
    return img[:, ::-1, :].copy()


def aug_rotate10(img: np.ndarray) -> np.ndarray:
    """Rotate image 10 degrees clockwise. Border pixels are reflected."""
    img_uint8 = (img * 255).clip(0, 255).astype(np.uint8)
    h, w = img_uint8.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -10, 1.0)
    rotated = cv2.warpAffine(img_uint8, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return rotated.astype(np.float32) / 255.0


def aug_translate(img: np.ndarray, shift_frac: float = 0.05) -> np.ndarray:
    """Shift image by 5% of its size in both axes. Purely geometric."""
    img_uint8 = (img * 255).clip(0, 255).astype(np.uint8)
    h, w = img_uint8.shape[:2]
    tx = int(w * shift_frac)
    ty = int(h * shift_frac)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    shifted = cv2.warpAffine(img_uint8, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return shifted.astype(np.float32) / 255.0


def aug_zoom(img: np.ndarray, scale: float = 0.90) -> np.ndarray:
    """Crop to 90% of image then resize back — simulates slight zoom. Purely geometric."""
    img_uint8 = (img * 255).clip(0, 255).astype(np.uint8)
    h, w = img_uint8.shape[:2]
    crop_h, crop_w = int(h * scale), int(w * scale)
    start_y = (h - crop_h) // 2
    start_x = (w - crop_w) // 2
    cropped = img_uint8[start_y:start_y + crop_h, start_x:start_x + crop_w]
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.float32) / 255.0


AUGMENTATIONS = {
    'flip':      aug_horizontal_flip,
    'rot10':     aug_rotate10,
    'translate': aug_translate,
    'zoom':      aug_zoom,
    # Excluded: vertical flip (anatomy), brightness/contrast (CLAHE conflict)
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate(output_dir: str = 'augmented_ims_clahe',
             img_dir: str = 'parteclasica/classicdata_RGB',
             excel_path: str = '../../Datos/Casos_cancer_red_241104_anon.xlsx',
             target_size: int = 128,
             clahe_clip: float = 2.0,
             seed: int = 42):

    if not os.path.exists(excel_path):
        excel_path = (
            '/Users/user/Documents/Joana/UNI/2025-2026/'
            'proj/qcnn/Datos/Casos_cancer_red_241104_anon.xlsx'
        )

    # 1. Load full raw dataset
    print('Loading dataset...')
    X_raw, y, _ = load_classic_data(img_dir, excel_path, target_size=target_size)

    # 2. Apply CLAHE to ALL images first
    print(f'Applying CLAHE (clip_limit={clahe_clip}) to {len(X_raw)} images...')
    X = np.array([apply_clahe(img, clip_limit=clahe_clip) for img in X_raw], dtype=np.float32)
    print('CLAHE done.')

    # 3. Outer test split — MUST match the optimizer's split exactly (same seed)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    for dev_idx, test_idx in sss.split(X, y):
        X_dev = X[dev_idx]
        y_dev = y[dev_idx]

    print(f'Dev set: {len(X_dev)} images  |  Test hold-out: {len(test_idx)} images')

    # 4. Create output directory
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, 'manifest.csv')

    # 5. Generate and save augmentations
    rows      = []
    skipped   = 0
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
                'orig_idx':  orig_idx,
                'aug_type':  aug_name,
                'file_path': fpath,
                'label':     int(label),
            })

    # 6. Write manifest
    with open(manifest_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['orig_idx', 'aug_type', 'file_path', 'label'])
        writer.writeheader()
        writer.writerows(rows)

    print(f'Generated: {generated}  |  Already existed (skipped): {skipped}')
    print(f'Manifest written to: {manifest_path}  ({len(rows)} entries)')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir',  default='augmented_ims_clahe')
    parser.add_argument('--img_dir',     default='parteclasica/classicdata_RGB')
    parser.add_argument('--excel_path',  default='../../Datos/Casos_cancer_red_241104_anon.xlsx')
    parser.add_argument('--target_size', type=int,   default=128)
    parser.add_argument('--clahe_clip',  type=float, default=2.0)
    parser.add_argument('--seed',        type=int,   default=42)
    args = parser.parse_args()

    generate(
        output_dir=args.output_dir,
        img_dir=args.img_dir,
        excel_path=args.excel_path,
        target_size=args.target_size,
        clahe_clip=args.clahe_clip,
        seed=args.seed,
    )
