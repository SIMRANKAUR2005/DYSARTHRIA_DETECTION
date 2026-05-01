"""
Training and Evaluation Engine for Transfer Learning Models.

Features:
  - Two-phase training: frozen backbone → fine-tuned backbone
  - Early stopping with patience
  - Learning rate scheduling (ReduceLROnPlateau)
  - Training history tracking (loss, accuracy per epoch)
  - Model checkpointing (saves best model)
"""

import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from config import (
    DEVICE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    PATIENCE, MODEL_SAVE_DIR
)
from models import count_parameters, unfreeze_last_n_layers


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience=PATIENCE, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


def train_one_epoch(model, dataloader, criterion, optimizer, device=DEVICE):
    """
    Train for one epoch.

    Returns:
        (epoch_loss, epoch_accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, dataloader, criterion, device=DEVICE):
    """
    Evaluate model on a dataset.

    Returns:
        (loss, accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def train_model(model, model_name, train_loader, val_loader,
                num_epochs=NUM_EPOCHS, lr=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY, device=DEVICE,
                fine_tune_epochs=10, fine_tune_lr=1e-5):
    """
    Full training pipeline with two phases:
      Phase 1: Train only the classifier head (backbone frozen)
      Phase 2: Fine-tune last layers of backbone + classifier

    Args:
        model: PyTorch model.
        model_name: Name string (for saving/logging).
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        num_epochs: Number of epochs for Phase 1.
        lr: Learning rate for Phase 1.
        weight_decay: L2 regularization.
        device: Training device.
        fine_tune_epochs: Number of epochs for Phase 2.
        fine_tune_lr: Learning rate for Phase 2.

    Returns:
        model: Best trained model.
        history: dict with training/validation loss and accuracy per epoch.
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
        "phase": []
    }

    best_val_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    save_path = os.path.join(MODEL_SAVE_DIR, f"{model_name}_best.pth")

    # ──────────── Phase 1: Train classifier only ────────────
    print(f"\n{'='*60}")
    print(f"  Phase 1: Training Classifier Head — {model_name}")
    print(f"{'='*60}")

    total, trainable = count_parameters(model)
    print(f"  Trainable: {trainable:,} / {total:,} parameters")

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=weight_decay
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)
    early_stopping = EarlyStopping(patience=PATIENCE)

    for epoch in range(num_epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        elapsed = time.time() - start_time

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["phase"].append("Phase 1")

        print(f"  Epoch [{epoch+1:2d}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} | "
              f"Time: {elapsed:.1f}s")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), save_path)

        # Early stopping
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"  ⚠ Early stopping at epoch {epoch+1}")
            break

    # ──────────── Phase 2: Fine-tune backbone ────────────
    print(f"\n{'='*60}")
    print(f"  Phase 2: Fine-tuning Backbone — {model_name}")
    print(f"{'='*60}")

    # Load best weights from Phase 1
    model.load_state_dict(best_model_wts)

    # Unfreeze last 2 layer groups
    unfreeze_last_n_layers(model, model_name, n=2)

    total, trainable = count_parameters(model)
    print(f"  Trainable: {trainable:,} / {total:,} parameters")

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=fine_tune_lr, weight_decay=weight_decay
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)
    early_stopping = EarlyStopping(patience=PATIENCE)

    for epoch in range(fine_tune_epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        elapsed = time.time() - start_time

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["phase"].append("Phase 2")

        print(f"  Epoch [{epoch+1:2d}/{fine_tune_epochs}] "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} | "
              f"Time: {elapsed:.1f}s")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), save_path)

        # Early stopping
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"  ⚠ Early stopping at epoch {epoch+1}")
            break

    # Load best model
    model.load_state_dict(best_model_wts)
    print(f"\n  ✓ Best Val Accuracy: {best_val_acc:.4f}")
    print(f"  ✓ Model saved to: {save_path}")

    return model, history


def get_predictions(model, dataloader, device=DEVICE):
    """
    Get all predictions and true labels from a DataLoader.

    Returns:
        (all_preds, all_labels, all_probs)
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    return all_preds, all_labels, all_probs
