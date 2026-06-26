
import os
import json
import torch
import optuna
import pandas as pd
import matplotlib.pyplot as plt
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice,
    plot_parallel_coordinate,
    plot_contour,
    plot_intermediate_values
)

def create_experiment_directory(aug_name, base_dir='optuna_results'):
    """Create directory structure for experiment results."""
    path = os.path.join(base_dir, aug_name)
    os.makedirs(path, exist_ok=True)
    os.makedirs(os.path.join(path, 'visualizations'), exist_ok=True)
    return path

def save_best_model(model, path):
    """Save model state dict."""
    torch.save(model.state_dict(), path)

def save_study_results(study, output_dir):
    """Save trials dataframe and best params."""
    # Best Params
    with open(os.path.join(output_dir, 'best_params.json'), 'w') as f:
        json.dump(study.best_trial.params, f, indent=4)
        
    # Trials DataFrame
    df = study.trials_dataframe()
    df.to_csv(os.path.join(output_dir, 'optuna_trials.csv'), index=False)

def generate_visualizations(study, output_dir):
    """Generate and save standard Optuna plots (HTML and PNG)."""
    
    # Generic save helper
    def save_plot(fig, name):
        try:
            # HTML (Interactive)
            fig.write_html(os.path.join(output_dir, f"{name}.html"))
            # PNG (Static) - Requires kaleido, skip if not present or fails
            # fig.write_image(os.path.join(output_dir, f"{name}.png")) 
        except Exception as e:
            print(f"Could not save {name}: {e}")

    print("Generating visualizations...")
    save_plot(plot_optimization_history(study), "optimization_history")
    save_plot(plot_param_importances(study), "param_importance")
    save_plot(plot_slice(study), "slice_plot")
    save_plot(plot_parallel_coordinate(study), "parallel_coordinate")
    
    try:
        save_plot(plot_contour(study), "contour_plot")
    except:
        pass # Contour might fail if not enough params
