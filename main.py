"""
Main Pipeline — Mel Spectrogram Transfer Learning for Audio Classification.

End-to-end pipeline:
  1. Generate Mel Spectrogram images from WAV files
  2. Create stratified train/val/test DataLoaders
  3. Train ResNet50, EfficientNet-B0, MobileNetV2 with transfer learning
  4. Evaluate all models on the test set
  5. Generate comparison plots and reports

Usage:
    python main.py                     # Run full pipeline
    python main.py --skip-mel          # Skip spectrogram generation (if already done)
    python main.py --models ResNet50   # Train only specific model(s)

Classes:
    F   — Female
    FC  — Female Child
    M   — Male
    MC  — Male Child
"""

import os
import sys
import json
import time
import argparse
import torch
import numpy as np
import pandas as pd

from config import (
    DEVICE, MODEL_NAMES, OUTPUT_DIR, PLOTS_DIR,
    MODEL_SAVE_DIR, NUM_CLASSES, CLASS_NAMES, SEED
)
from dataset import get_dataloaders, set_seed
from models import get_model, count_parameters
from train import train_model, get_predictions
from visualize import (
    plot_training_history,
    plot_confusion_matrix,
    plot_normalized_confusion_matrix,
    print_classification_report,
    compute_metrics,
    plot_model_comparison,
    plot_sample_predictions,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Mel Spectrogram Transfer Learning Pipeline")
    parser.add_argument("--skip-mel", action="store_true",
                        help="Skip Mel Spectrogram generation (use pre-generated)")
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES,
                        help=f"Models to train. Options: {MODEL_NAMES}")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of training epochs (Phase 1)")
    parser.add_argument("--fine-tune-epochs", type=int, default=10,
                        help="Number of fine-tuning epochs (Phase 2)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate")
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 70)
    print("  MEL SPECTROGRAM TRANSFER LEARNING PIPELINE")
    print("  Audio Classification: F / FC / M / MC")
    print("=" * 70)
    print(f"\n  Device: {DEVICE}")
    print(f"  Models: {args.models}")
    print(f"  Seed:   {SEED}")

    set_seed(SEED)

    # ──────────── Step 1: Generate Mel Spectrograms ────────────
    if not args.skip_mel:
        print("\n" + "─" * 70)
        print("  STEP 1: Generating Mel Spectrogram Images")
        print("─" * 70)
        from generate_mel_spectrograms import main as generate_mel
        generate_mel()
    else:
        print("\n  ⏭ Skipping Mel Spectrogram generation (--skip-mel)")

    # ──────────── Step 2: Load Data ────────────
    print("\n" + "─" * 70)
    print("  STEP 2: Loading Dataset & Creating DataLoaders")
    print("─" * 70)

    train_loader, val_loader, test_loader, class_names, class_to_idx = get_dataloaders()

    # Override batch size if specified
    if args.batch_size:
        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_loader.dataset, batch_size=args.batch_size,
                                  shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_loader.dataset, batch_size=args.batch_size,
                                shuffle=False, num_workers=0, pin_memory=True)
        test_loader = DataLoader(test_loader.dataset, batch_size=args.batch_size,
                                 shuffle=False, num_workers=0, pin_memory=True)

    # ──────────── Step 3: Train Models ────────────
    all_results = {}
    all_histories = {}
    all_metrics = {}

    for model_name in args.models:
        print("\n" + "═" * 70)
        print(f"  STEP 3: Training {model_name}")
        print("═" * 70)

        # Build model
        model = get_model(model_name, num_classes=NUM_CLASSES, freeze_backbone=True)
        total, trainable = count_parameters(model)
        print(f"\n  Architecture: {model_name}")
        print(f"  Total Parameters:     {total:>12,}")
        print(f"  Trainable Parameters: {trainable:>12,}")

        # Train
        from config import NUM_EPOCHS, LEARNING_RATE
        epochs = args.epochs if args.epochs else NUM_EPOCHS
        lr = args.lr if args.lr else LEARNING_RATE

        start_time = time.time()
        model, history = train_model(
            model, model_name, train_loader, val_loader,
            num_epochs=epochs, lr=lr,
            fine_tune_epochs=args.fine_tune_epochs
        )
        train_time = time.time() - start_time
        print(f"\n  Total training time: {train_time:.1f}s ({train_time/60:.1f} min)")

        all_histories[model_name] = history

        # ──────────── Step 4: Evaluate on Test Set ────────────
        print(f"\n  Evaluating {model_name} on Test Set...")
        y_pred, y_true, y_probs = get_predictions(model, test_loader, DEVICE)

        metrics = compute_metrics(y_true, y_pred)
        metrics["train_time_sec"] = train_time
        all_metrics[model_name] = metrics

        # Store results
        all_results[model_name] = {
            "model": model,
            "history": history,
            "y_true": y_true,
            "y_pred": y_pred,
            "y_probs": y_probs,
            "metrics": metrics,
        }

        # Print report
        print_classification_report(y_true, y_pred, model_name, class_names)
        print(f"  Test Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Test Precision: {metrics['precision']:.4f}")
        print(f"  Test Recall:    {metrics['recall']:.4f}")
        print(f"  Test F1-Score:  {metrics['f1']:.4f}")

    # ──────────── Step 5: Visualizations ────────────
    print("\n" + "─" * 70)
    print("  STEP 5: Generating Visualizations")
    print("─" * 70)

    for model_name, result in all_results.items():
        print(f"\n  Plotting for {model_name}...")

        # Training curves
        plot_training_history(result["history"], model_name)

        # Confusion matrices
        plot_confusion_matrix(result["y_true"], result["y_pred"], model_name, class_names)
        plot_normalized_confusion_matrix(result["y_true"], result["y_pred"], model_name, class_names)

        # Sample predictions
        plot_sample_predictions(
            result["model"], test_loader, model_name,
            class_names, device=DEVICE
        )

    # Model comparison
    if len(all_metrics) > 1:
        print(f"\n  Plotting model comparison...")
        plot_model_comparison(all_metrics)

    # ──────────── Step 6: Summary Report ────────────
    print("\n" + "═" * 70)
    print("  FINAL RESULTS SUMMARY")
    print("═" * 70)

    summary_data = []
    for model_name, metrics in all_metrics.items():
        summary_data.append({
            "Model": model_name,
            "Accuracy": f"{metrics['accuracy']:.4f}",
            "Precision": f"{metrics['precision']:.4f}",
            "Recall": f"{metrics['recall']:.4f}",
            "F1-Score": f"{metrics['f1']:.4f}",
            "Train Time": f"{metrics['train_time_sec']:.1f}s",
        })

    df_summary = pd.DataFrame(summary_data)
    print(f"\n{df_summary.to_string(index=False)}")

    # Find best model
    best_model = max(all_metrics, key=lambda x: all_metrics[x]["f1"])
    print(f"\n  🏆 Best Model (by F1-Score): {best_model}")
    print(f"     F1-Score: {all_metrics[best_model]['f1']:.4f}")
    print(f"     Accuracy: {all_metrics[best_model]['accuracy']:.4f}")

    # Save summary to JSON
    summary_path = os.path.join(OUTPUT_DIR, "results_summary.json")
    save_metrics = {k: {mk: float(mv) if isinstance(mv, (np.floating, float)) else mv
                        for mk, mv in v.items()}
                    for k, v in all_metrics.items()}
    with open(summary_path, "w") as f:
        json.dump(save_metrics, f, indent=2)
    print(f"\n  Results saved to: {summary_path}")

    # Save summary to CSV
    csv_path = os.path.join(OUTPUT_DIR, "results_summary.csv")
    df_summary.to_csv(csv_path, index=False)
    print(f"  CSV saved to: {csv_path}")

    print(f"\n  All plots saved to: {PLOTS_DIR}")
    print(f"  All models saved to: {MODEL_SAVE_DIR}")
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
