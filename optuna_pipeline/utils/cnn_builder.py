
import torch
import torch.nn as nn
import torch.nn.functional as F

class OptunaCNN(nn.Module):
    """
    Flexible CNN architecture for Optuna optimization.
    Builds custom CNN based on trial hyperparameters.
    """
    def __init__(self, trial, input_channels=3, num_classes=1):
        super(OptunaCNN, self).__init__()
        
        # --- Hyperparameters ---
        self.n_blocks = trial.suggest_int('n_conv_blocks', 3, 6)
        self.initial_filters = trial.suggest_categorical('initial_filters', [16, 32, 64])
        self.filter_growth = trial.suggest_categorical('filter_growth', ['linear', 'exponential'])
        self.kernel_size = trial.suggest_categorical('kernel_size', [3, 5])
        self.pooling_type = trial.suggest_categorical('pooling_type', ['max', 'avg'])
        self.use_batchnorm = trial.suggest_categorical('use_batchnorm', [True, False])
        self.dropout_conv = trial.suggest_float('dropout_conv', 0.1, 0.4)
        
        # HEAD params
        self.use_global_pooling = trial.suggest_categorical('use_global_pooling', [True, False])
        self.n_dense_layers = trial.suggest_int('n_dense_layers', 1, 3)
        self.dense_units = trial.suggest_int('dense_units', 64, 512, step=64)
        self.dropout_dense = trial.suggest_float('dropout_dense', 0.3, 0.6)
        
        # --- Build Feature Extractor ---
        layers = []
        in_c = input_channels
        out_c = self.initial_filters
        
        for i in range(self.n_blocks):
            # Conv Layer
            layers.append(
                nn.Conv2d(in_c, out_c, kernel_size=self.kernel_size, padding='same', bias=not self.use_batchnorm)
            )
            
            # Batch Norm
            if self.use_batchnorm:
                layers.append(nn.BatchNorm2d(out_c))
            
            # Activation
            layers.append(nn.ReLU())
            
            # Pooling
            if self.pooling_type == 'max':
                layers.append(nn.MaxPool2d(kernel_size=2))
            else:
                layers.append(nn.AvgPool2d(kernel_size=2))
                
            # Dropout
            layers.append(nn.Dropout2d(self.dropout_conv))
            
            # Prepare for next block
            in_c = out_c
            if self.filter_growth == 'exponential':
                out_c *= 2
            else:
                out_c += self.initial_filters
        
        self.features = nn.Sequential(*layers)
        self.final_conv_channels = in_c
        
        # --- Build Classifier Head ---
        if self.use_global_pooling:
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
            input_dim = self.final_conv_channels
        else:
            self.global_pool = nn.Flatten()
            # Calculate flattened size assuming 128x128 input and n_blocks poolings
            # output_size = 128 / (2^n_blocks)
            final_spatial = 128 // (2 ** self.n_blocks)
            if final_spatial < 1: final_spatial = 1
            input_dim = self.final_conv_channels * (final_spatial ** 2)
            
        head_layers = []
        curr_dim = input_dim
        
        for _ in range(self.n_dense_layers):
            head_layers.append(nn.Linear(curr_dim, self.dense_units))
            head_layers.append(nn.ReLU())
            head_layers.append(nn.Dropout(self.dropout_dense))
            curr_dim = self.dense_units
            
        head_layers.append(nn.Linear(curr_dim, num_classes))
        self.classifier = nn.Sequential(*head_layers)
        
    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        if self.use_global_pooling:
            x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
