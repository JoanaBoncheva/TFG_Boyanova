
import torch
from torchvision import transforms

def get_transforms(strategy='no_aug', target_size=128):
    """
    Get training and validation transforms based on strategy.
    
    Args:
        strategy (str): 'no_aug' (baseline).
        target_size (int): Input image size.
        
    Returns:
        train_transforms, val_transforms
    """
    
    # Normalization stats (ImageNet defaults or custom)
    # Using simple 0.5 for now as per previous scripts, or 0-1 range
    # Note: load_classic_data returns float32 [0, 1]. Data loader converts to Tensor.
    # If using PyTorch transforms, we expect PIL or Tensor. 
    # Since our utils.split_dataset returns Tensors from numpy arrays, validation is usually applied *before* or during loading.
    
    # IMPORTANT: The current 'split_dataset' in parteclasica/utils.py takes already preprocessed numpy arrays (resized and normalized).
    # So 'transforms' here might be redundant if data is already loaded.
    # However, if we want ON-THE-FLY augmentation, we need to apply it on TensorDataset or custom Dataset.
    
    # For 'no_aug', we verify that input is tensor float [0,1].
    
    # Since we are using pre-loaded arrays in memory (X, y), they are already resized.
    # So validation transforms = Identity (or ToTensor if not already).
    
    pass 
    # This file might be unneeded if we use the existing `load_classic_data` which does resize+norm.
    # But for extensibility, we define it.
    
    return None, None
