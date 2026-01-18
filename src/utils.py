"""
DendriViT - Utility functions for training, evaluation, and visualization.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
from typing import Dict, List, Optional, Tuple, Any
import wandb
from tqdm import tqdm
import os
import json
from datetime import datetime


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
) -> Dict[str, float]:
    """
    Train the model for one epoch.

    Args:
        model: PyTorch model
        dataloader: Training dataloader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on
        scheduler: Optional learning rate scheduler

    Returns:
        Dictionary with training metrics
    """
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch in pbar:
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()

        outputs = model(pixel_values=pixel_values, labels=labels)
        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)

    return {
        'train_loss': avg_loss,
        'train_accuracy': accuracy,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    return_predictions: bool = False
) -> Dict[str, Any]:
    """
    Evaluate the model on a dataset.

    Args:
        model: PyTorch model
        dataloader: Evaluation dataloader
        criterion: Loss function
        device: Device to evaluate on
        return_predictions: Whether to return all predictions

    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc="Evaluating", leave=False)
    for batch in pbar:
        pixel_values = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(pixel_values=pixel_values, labels=labels)
        loss = outputs.loss

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0
    )

    results = {
        'val_loss': avg_loss,
        'val_accuracy': accuracy,
        'val_precision': precision,
        'val_recall': recall,
        'val_f1': f1,
    }

    if return_predictions:
        results['predictions'] = np.array(all_preds)
        results['labels'] = np.array(all_labels)

    return results


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Optional list of class names
        title: Plot title
        save_path: Optional path to save the figure

    Returns:
        Matplotlib figure
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    if class_names is None:
        class_names = [str(i) for i in range(len(cm))]

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel='True label',
        xlabel='Predicted label'
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_training_curves(
    history: Dict[str, List[float]],
    title: str = "Training Curves",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot training and validation curves.

    Args:
        history: Dictionary with 'train_loss', 'val_loss', 'train_accuracy', 'val_accuracy'
        title: Plot title
        save_path: Optional path to save the figure

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    epochs = range(1, len(history.get('train_loss', [])) + 1)

    if 'train_loss' in history:
        axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    if 'val_loss' in history:
        axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy plot
    if 'train_accuracy' in history:
        axes[1].plot(epochs, history['train_accuracy'], 'b-', label='Train Accuracy')
    if 'val_accuracy' in history:
        axes[1].plot(epochs, history['val_accuracy'], 'r-', label='Val Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Accuracy Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_comparison_bar_chart(
    models_data: List[Dict[str, Any]],
    title: str = "Model Comparison",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create the "money shot" bar chart comparing models.

    Args:
        models_data: List of dicts with 'name', 'params_ratio', 'accuracy'
            Example: [
                {'name': 'Baseline ViT', 'params_ratio': 100, 'accuracy': 0.95},
                {'name': 'Compressed ViT', 'params_ratio': 25, 'accuracy': 0.82},
                {'name': 'Compressed Dendritic ViT', 'params_ratio': 25, 'accuracy': 0.93},
            ]
        title: Plot title
        save_path: Optional path to save the figure

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    names = [d['name'] for d in models_data]
    params_ratios = [d['params_ratio'] for d in models_data]
    accuracies = [d['accuracy'] * 100 for d in models_data]  # Convert to percentage

    colors = ['#2196F3', '#FF9800', '#4CAF50'][:len(models_data)]

    # Parameter ratio chart
    bars1 = axes[0].bar(names, params_ratios, color=colors, edgecolor='black', linewidth=1.2)
    axes[0].set_ylabel('Parameters (% of Baseline)', fontsize=12)
    axes[0].set_title('Model Size Comparison', fontsize=14)
    axes[0].set_ylim(0, 120)
    for bar, ratio in zip(bars1, params_ratios):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2,
                    f'{ratio:.0f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Accuracy chart
    bars2 = axes[1].bar(names, accuracies, color=colors, edgecolor='black', linewidth=1.2)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Model Accuracy Comparison', fontsize=14)
    axes[1].set_ylim(0, 105)
    for bar, acc in zip(bars2, accuracies):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                    f'{acc:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.setp(axes[0].get_xticklabels(), rotation=15, ha="right")
    plt.setp(axes[1].get_xticklabels(), rotation=15, ha="right")

    fig.suptitle(title, fontsize=16, fontweight='bold')
    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')

    return fig


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    path: str,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
):
    """Save a training checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()

    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
) -> Tuple[int, Dict[str, float]]:
    """Load a training checkpoint."""
    checkpoint = torch.load(path, map_location='cpu')

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    return checkpoint['epoch'], checkpoint.get('metrics', {})


def save_results(
    results: Dict[str, Any],
    path: str
):
    """Save results to a JSON file."""
    # Convert numpy arrays to lists for JSON serialization
    serializable = {}
    for k, v in results.items():
        if isinstance(v, np.ndarray):
            serializable[k] = v.tolist()
        elif isinstance(v, (np.float32, np.float64)):
            serializable[k] = float(v)
        elif isinstance(v, (np.int32, np.int64)):
            serializable[k] = int(v)
        else:
            serializable[k] = v

    with open(path, 'w') as f:
        json.dump(serializable, f, indent=2)


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = 'max'
    ):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as an improvement
            mode: 'max' for metrics like accuracy, 'min' for loss
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


def setup_wandb(
    project: str = "dendrivit",
    name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None
) -> Any:
    """
    Initialize Weights & Biases logging.

    Args:
        project: W&B project name
        name: Run name
        config: Configuration dictionary to log
        tags: Optional list of tags

    Returns:
        W&B run object
    """
    if name is None:
        name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    run = wandb.init(
        project=project,
        name=name,
        config=config,
        tags=tags,
        reinit=True
    )

    return run


def log_to_wandb(metrics: Dict[str, Any], step: Optional[int] = None):
    """Log metrics to W&B."""
    wandb.log(metrics, step=step)


def finish_wandb():
    """Finish the W&B run."""
    wandb.finish()


if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")

    # Test device detection
    device = get_device()
    print(f"Using device: {device}")

    # Test comparison bar chart
    test_data = [
        {'name': 'Baseline ViT', 'params_ratio': 100, 'accuracy': 0.95},
        {'name': 'Compressed ViT', 'params_ratio': 25, 'accuracy': 0.82},
        {'name': 'Dendritic ViT', 'params_ratio': 25, 'accuracy': 0.93},
    ]
    fig = plot_comparison_bar_chart(test_data, save_path='test_comparison.png')
    print("Comparison chart saved to test_comparison.png")

    # Test training curves
    test_history = {
        'train_loss': [1.0, 0.8, 0.6, 0.5, 0.4],
        'val_loss': [1.1, 0.9, 0.7, 0.6, 0.55],
        'train_accuracy': [0.6, 0.7, 0.8, 0.85, 0.9],
        'val_accuracy': [0.55, 0.65, 0.75, 0.8, 0.82],
    }
    fig = plot_training_curves(test_history, save_path='test_curves.png')
    print("Training curves saved to test_curves.png")

    print("All utility tests passed!")
