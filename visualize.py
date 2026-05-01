"""
Visualization utilities for model evaluation and comparison.

Generates:
  - Training/Validation loss & accuracy curves
  - Confusion matrices (per model)
  - Classification reports
  - Model comparison bar charts
  - Sample Mel Spectrogram grid with predictions
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score
)

from config import PLOTS_DIR, CLASS_NAMES


def plot_training_history(history, model_name, save_dir=PLOTS_DIR):
    """
    Plot training and validation loss/accuracy curves.

    Args:
        history: dict with train_loss, train_acc, val_loss, val_acc, phase.
        model_name: Model name for the title.
        save_dir: Directory to save plots.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} — Training History", fontsize=16, fontweight="bold")

    # Find phase boundary
    phase1_end = sum(1 for p in history["phase"] if p == "Phase 1")

    # Loss plot
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], "b-", label="Train Loss", linewidth=2)
    ax.plot(epochs, history["val_loss"], "r-", label="Val Loss", linewidth=2)
    if phase1_end < len(epochs):
        ax.axvline(x=phase1_end + 0.5, color="gray", linestyle="--", alpha=0.7, label="Phase 2 Start")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Accuracy plot
    ax = axes[1]
    ax.plot(epochs, history["train_acc"], "b-", label="Train Acc", linewidth=2)
    ax.plot(epochs, history["val_acc"], "r-", label="Val Acc", linewidth=2)
    if phase1_end < len(epochs):
        ax.axvline(x=phase1_end + 0.5, color="gray", linestyle="--", alpha=0.7, label="Phase 2 Start")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_training_history.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_confusion_matrix(y_true, y_pred, model_name, class_names=CLASS_NAMES,
                          save_dir=PLOTS_DIR):
    """
    Plot and save a confusion matrix heatmap.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        model_name: Model name for the title.
        class_names: List of class names.
        save_dir: Directory to save plots.
    """
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, cbar_kws={"shrink": 0.8}
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=14, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    return cm


def plot_normalized_confusion_matrix(y_true, y_pred, model_name,
                                      class_names=CLASS_NAMES, save_dir=PLOTS_DIR):
    """Plot a normalized (percentage) confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_normalized, annot=True, fmt=".1f", cmap="Oranges",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, cbar_kws={"shrink": 0.8}
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(f"{model_name} — Normalized Confusion Matrix (%)", fontsize=14, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_confusion_matrix_normalized.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def print_classification_report(y_true, y_pred, model_name, class_names=CLASS_NAMES):
    """Print a detailed classification report."""
    print(f"\n{'='*60}")
    print(f"  Classification Report — {model_name}")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))


def compute_metrics(y_true, y_pred):
    """
    Compute classification metrics.

    Returns:
        dict with accuracy, precision, recall, f1 (all macro-averaged).
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def plot_model_comparison(all_metrics, save_dir=PLOTS_DIR):
    """
    Plot a grouped bar chart comparing all models across metrics.

    Args:
        all_metrics: dict of {model_name: {metric: value}}.
        save_dir: Directory to save plots.
    """
    model_names = list(all_metrics.keys())
    metric_names = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(metric_names))
    width = 0.25
    offsets = np.linspace(-width, width, len(model_names))

    colors = ["#3498db", "#e74c3c", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (model_name, color) in enumerate(zip(model_names, colors)):
        values = [all_metrics[model_name][m] for m in metric_names]
        bars = ax.bar(x + offsets[i], values, width * 0.9, label=model_name,
                      color=color, alpha=0.85, edgecolor="white", linewidth=0.5)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison — Test Set Performance", fontsize=16, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.legend(fontsize=11, loc="lower right")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(save_dir, "model_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_sample_predictions(model, dataloader, model_name, class_names=CLASS_NAMES,
                            n_samples=12, device="cpu", save_dir=PLOTS_DIR):
    """
    Plot a grid of sample images with true and predicted labels.

    Args:
        model: Trained model.
        dataloader: Test DataLoader.
        model_name: Model name for the title.
        class_names: List of class names.
        n_samples: Number of samples to show.
        device: Device for inference.
        save_dir: Directory to save plots.
    """
    import torch

    model.eval()
    images, labels = next(iter(dataloader))
    images = images[:n_samples]
    labels = labels[:n_samples]

    with torch.no_grad():
        outputs = model(images.to(device))
        _, preds = torch.max(outputs, 1)
        preds = preds.cpu()

    # Denormalize for display
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    n_cols = 4
    n_rows = (n_samples + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    fig.suptitle(f"{model_name} — Sample Predictions", fontsize=14, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        if i < len(images):
            img = images[i].permute(1, 2, 0).numpy()
            img = std * img + mean
            img = np.clip(img, 0, 1)

            true_label = class_names[labels[i]]
            pred_label = class_names[preds[i]]
            color = "green" if true_label == pred_label else "red"

            ax.imshow(img)
            ax.set_title(f"True: {true_label}\nPred: {pred_label}",
                        fontsize=9, color=color, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    path = os.path.join(save_dir, f"{model_name}_sample_predictions.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")
