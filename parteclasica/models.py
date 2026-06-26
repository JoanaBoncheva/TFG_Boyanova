
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torchvision.models import densenet121, DenseNet121_Weights

class BaselineCNN(nn.Module):
    """
    Baseline CNN for Oral Cancer Classification (Small Data Regime).
    """
    def __init__(self, num_classes=2):
        super(BaselineCNN, self).__init__()
        
        # Block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding='same', bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        
        # Block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding='same', bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        
        # Block 3
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding='same', bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        
        # Head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)
        
        self._initialize_weights()

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1); init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, 0, 0.01); init.constant_(m.bias, 0)

class FocalLoss(nn.Module):
    """
    Focal Loss implementation.
    
    Formula: FL = -alpha * (1-pt)^gamma * log(pt)
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha (float, optional): Weighting factor. If None, no weighting.
            gamma (float): Focusing parameter (default: 2.0).
            reduction (str): 'mean' or 'sum'.
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            # Alpha weighting: alpha for class 1, 1-alpha for class 0
            if self.alpha >= 0: # Ensure valid alpha
                alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
                focal_loss = alpha_t * focal_loss
            
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

if __name__ == "__main__":
    model = BaselineCNN(num_classes=2)
    x = torch.randn(2, 3, 128, 128)
    y = model(x)
    print(f"Output shape: {y.shape}")

class OptimizedBaselineCNN(nn.Module):
    """
    Optimized CNN Architecture found via Optuna (No Augmentation).
    Params:
    - Blocks: 4, Initial Filters: 64, Growth: Exponential (64->128->256->512)
    - Kernel: 3, Pooling: Avg
    - Dropout Conv: 0.292, Dropout Dense: 0.554
    - Dense Layers: 1 (512 units)
    """
    def __init__(self, num_classes=2):
        super(OptimizedBaselineCNN, self).__init__()
        
        # --- Feature Extractor (4 Blocks) ---
        self.features = nn.Sequential(
            # Block 1 (64 filters)
            nn.Conv2d(3, 64, kernel_size=3, padding='same', bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),
            nn.Dropout2d(p=0.292),
            
            # Block 2 (128 filters)
            nn.Conv2d(64, 128, kernel_size=3, padding='same', bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),
            nn.Dropout2d(p=0.292),
            
            # Block 3 (256 filters)
            nn.Conv2d(128, 256, kernel_size=3, padding='same', bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),
            nn.Dropout2d(p=0.292),
            
            # Block 4 (512 filters)
            nn.Conv2d(256, 512, kernel_size=3, padding='same', bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),
            nn.Dropout2d(p=0.292),
        )
        
        # --- Classifier Head ---
        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Dense Layers (1 layer of 512 units)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512), # Input 512 from last conv block
            nn.ReLU(),
            nn.Dropout(p=0.554),
            
            nn.Linear(512, num_classes)
        )
        
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1); init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, 0, 0.01); init.constant_(m.bias, 0)


class KFoldBaselineV2CNN(nn.Module):
    """
    CNN architecture found via Optuna (kfold_baseline_v2 experiment, K-Fold CV,
    corrected weight-decay methodology).

    Source: optuna_results/kfold_baseline_v2/best_params.json
    Best CV F1 (5-fold average): ~0.676

    Architecture (derived from OptunaCNN builder rules):
        n_conv_blocks      : 3
        initial_filters    : 16  (linear growth → 16, 32, 48)
        kernel_size        : 5
        pooling_type       : avg
        use_batchnorm      : True
        dropout_conv       : 0.1829
        use_global_pooling : False → Flatten (48 × 16 × 16 = 12 288 features)
        n_dense_layers     : 2  (each 64 units)
        dropout_dense      : 0.5042

    Training reference:
        optimizer   : Adam  (lr=1.08e-4, weight_decay=0)
        loss        : FocalLoss(alpha=0.6, gamma=3.5)
        scheduler   : ReduceLROnPlateau(mode='max', patience=5, factor=0.5)
        batch_size  : 8
    """

    def __init__(self, num_classes: int = 2, input_channels: int = 3):
        super().__init__()

        dropout_conv  = 0.1829
        dropout_dense = 0.5042

        # ---- Feature extractor (3 blocks, linear growth: 16 → 32 → 48) ----
        self.features = nn.Sequential(
            # Block 1 — 16 filters
            nn.Conv2d(input_channels, 16, kernel_size=5, padding='same', bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 128 → 64
            nn.Dropout2d(p=dropout_conv),

            # Block 2 — 32 filters (16 + 16)
            nn.Conv2d(16, 32, kernel_size=5, padding='same', bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 64 → 32
            nn.Dropout2d(p=dropout_conv),

            # Block 3 — 48 filters (32 + 16)
            nn.Conv2d(32, 48, kernel_size=5, padding='same', bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 32 → 16
            nn.Dropout2d(p=dropout_conv),
        )

        # ---- Classifier head ----
        # use_global_pooling=False: flatten 48 × 16 × 16 = 12 288
        flatten_dim = 48 * 16 * 16   # 12 288

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_dim, 64),
            nn.ReLU(),
            nn.Dropout(p=dropout_dense),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(p=dropout_dense),
            nn.Linear(64, num_classes),
        )

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, 0, 0.01)
                init.constant_(m.bias, 0)


class ClassicAugCNN(nn.Module):
    """
    CNN optimized via Optuna with offline classic augmentation (classic_aug_baseline).

    Source: optuna_results/classic_aug_baseline/best_params.json

    Architecture (derived from OptunaCNN builder rules):
        n_conv_blocks      : 3
        initial_filters    : 32  (linear growth → 32, 64, 96)
        kernel_size        : 3
        pooling_type       : avg
        use_batchnorm      : False  → Conv bias=True, no BN layers
        dropout_conv       : 0.3935
        use_global_pooling : True  → AdaptiveAvgPool2d(1,1) → 96 features
        n_dense_layers     : 1  (320 units)
        dropout_dense      : 0.3658

    Training reference:
        optimizer   : Adam  (lr=1.76e-4, weight_decay=0.0)
        loss        : FocalLoss(alpha=0.6, gamma=0.5)
        scheduler   : None
        batch_size  : 8

    Data loading:
        Training set must include original images + augmented variants loaded via
        load_manifest() and load_augmented_for_indices() from classic_aug_optimizer.py.
        Validation and test sets use clean original images only.
        Use WeightedRandomSampler on the concatenated (original + augmented) y_train.
    """

    def __init__(self, num_classes: int = 2, input_channels: int = 3):
        super().__init__()

        dropout_conv  = 0.3935
        dropout_dense = 0.3658

        # ---- Feature extractor (3 blocks, linear growth: 32 → 64 → 96) ----
        # use_batchnorm=False → bias=True on Conv2d layers, no BatchNorm
        self.features = nn.Sequential(
            # Block 1 — 32 filters
            nn.Conv2d(input_channels, 32, kernel_size=3, padding='same', bias=True),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 128 → 64
            nn.Dropout2d(p=dropout_conv),

            # Block 2 — 64 filters (32 + 32)
            nn.Conv2d(32, 64, kernel_size=3, padding='same', bias=True),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 64 → 32
            nn.Dropout2d(p=dropout_conv),

            # Block 3 — 96 filters (64 + 32)
            nn.Conv2d(64, 96, kernel_size=3, padding='same', bias=True),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 32 → 16
            nn.Dropout2d(p=dropout_conv),
        )

        # ---- Global Average Pooling → 96 features ----
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # ---- Classifier head (1 dense layer of 320 units) ----
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96, 320),
            nn.ReLU(),
            nn.Dropout(p=dropout_dense),
            nn.Linear(320, num_classes),
        )

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, 0, 0.01)
                init.constant_(m.bias, 0)


class ClaheOptimizedCNN(nn.Module):
    """
    CNN optimized via Optuna on CLAHE-preprocessed images (clahe_kfold_baseline).

    Source: optuna_results/clahe_kfold_baseline/best_params.json

    Architecture (derived from OptunaCNN builder rules):
        n_conv_blocks      : 5
        initial_filters    : 64  (exponential growth → 64, 128, 256, 512, 1024)
        kernel_size        : 5
        pooling_type       : avg
        use_batchnorm      : True  → bias=False on Conv2d
        dropout_conv       : 0.1033
        use_global_pooling : True  → AdaptiveAvgPool2d(1,1) → 1024 features
        n_dense_layers     : 3  (256 units each)
        dropout_dense      : 0.3332

    Training reference:
        optimizer    : AdamW  (lr=6.07e-4, weight_decay=3.97e-3)
        loss         : FocalLoss(alpha=0.4, gamma=2.5)
        scheduler    : None
        batch_size   : 32

    IMPORTANT — Input preprocessing:
        All images (train, val, test) must be CLAHE-preprocessed before loading.
        Apply: X = np.array([apply_clahe(img, clip_limit=2.0) for img in X_raw])
        Only training images should use WeightedRandomSampler for class balancing.
    """

    def __init__(self, num_classes: int = 2, input_channels: int = 3):
        super().__init__()

        dropout_conv  = 0.4     # increased from 0.1033 to reduce overfitting
        dropout_dense = 0.3332

        # ---- Feature extractor (5 blocks, exponential growth: 64→128→256→512→1024) ----
        self.features = nn.Sequential(
            # Block 1 — 64 filters
            nn.Conv2d(input_channels, 64, kernel_size=5, padding='same', bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 128 → 64
            nn.Dropout2d(p=dropout_conv),

            # Block 2 — 128 filters
            nn.Conv2d(64, 128, kernel_size=5, padding='same', bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 64 → 32
            nn.Dropout2d(p=dropout_conv),

            # Block 3 — 256 filters
            nn.Conv2d(128, 256, kernel_size=5, padding='same', bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 32 → 16
            nn.Dropout2d(p=dropout_conv),

            # Block 4 — 512 filters
            nn.Conv2d(256, 512, kernel_size=5, padding='same', bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 16 → 8
            nn.Dropout2d(p=dropout_conv),

            # Block 5 — 1024 filters
            nn.Conv2d(512, 1024, kernel_size=5, padding='same', bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2),          # 8 → 4
            nn.Dropout2d(p=dropout_conv),
        )

        # ---- Global Average Pooling → 1024 features ----
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # ---- Classifier head (3 dense layers of 256 units) ----
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(p=dropout_dense),
            nn.Linear(256, 256),  nn.ReLU(), nn.Dropout(p=dropout_dense),
            nn.Linear(256, 256),  nn.ReLU(), nn.Dropout(p=dropout_dense),
            nn.Linear(256, num_classes),
        )

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, 0, 0.01)
                init.constant_(m.bias, 0)

class DenseNet121Optuna(nn.Module):
    """
    DenseNet121 architecture for Optuna optimization.
    Allows unfreezing the last N DenseBlocks for fine-tuning.
    """
    def __init__(self, num_classes=2, dropout_rate=0.5, unfreeze_blocks=0):
        super(DenseNet121Optuna, self).__init__()
        
        # Load pretrained DenseNet121
        self.densenet = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
        
        # Freeze all features initially
        for param in self.densenet.features.parameters():
            param.requires_grad = False
            
        # Unfreeze the last `unfreeze_blocks` denseblocks
        # DenseNet121 blocks: denseblock1, transition1, denseblock2, transition2, denseblock3, transition3, denseblock4, norm5
        blocks_to_unfreeze = []
        if unfreeze_blocks >= 1:
            blocks_to_unfreeze.extend(['denseblock4', 'norm5'])
        if unfreeze_blocks >= 2:
            blocks_to_unfreeze.extend(['denseblock3', 'transition3'])
        if unfreeze_blocks >= 3:
            blocks_to_unfreeze.extend(['denseblock2', 'transition2'])
        if unfreeze_blocks >= 4:
            blocks_to_unfreeze.extend(['denseblock1', 'transition1', 'conv0', 'norm0', 'relu0', 'pool0'])
            
        for name, module in self.densenet.features.named_children():
            if name in blocks_to_unfreeze:
                for param in module.parameters():
                    param.requires_grad = True

        # Replace classifier
        num_features = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, num_classes)
        )
        
    def forward(self, x):
        return self.densenet(x)
