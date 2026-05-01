"""
Custom Dataset and DataLoader utilities for Mel Spectrogram images.

Provides:
  - MelSpectrogramDataset: PyTorch Dataset using ImageFolder-style layout
  - Data augmentation transforms for train/val/test
  - get_dataloaders(): returns train, val, test DataLoaders with stratified split
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

from config import (
    MEL_SPEC_DIR, IMG_SIZE, BATCH_SIZE, NUM_WORKERS, PIN_MEMORY,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED, DEVICE
)


def set_seed(seed=SEED):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transforms():
    """
    Get data transforms for train, validation, and test sets.

    Training uses data augmentation; val/test use only normalization.

    Returns:
        dict with 'train', 'val', 'test' transforms.
    """
    # ImageNet normalization (used by all pretrained models)
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return {
        "train": train_transform,
        "val": val_test_transform,
        "test": val_test_transform,
    }


def get_dataloaders():
    """
    Create stratified train/val/test DataLoaders from mel_spectrograms directory.

    The mel_spectrograms directory is expected to have ImageFolder structure:
        mel_spectrograms/
            F/   *.png
            FC/  *.png
            M/   *.png
            MC/  *.png

    Returns:
        train_loader, val_loader, test_loader, class_names, class_to_idx
    """
    set_seed()

    transform_dict = get_transforms()

    # Load full dataset to get labels for stratified splitting
    full_dataset = datasets.ImageFolder(
        root=MEL_SPEC_DIR,
        transform=transform_dict["train"]  # placeholder, will override per subset
    )

    class_names = full_dataset.classes
    class_to_idx = full_dataset.class_to_idx
    targets = np.array(full_dataset.targets)
    indices = np.arange(len(full_dataset))

    print(f"\nDataset Summary:")
    print(f"  Total samples: {len(full_dataset)}")
    print(f"  Classes: {class_names}")
    print(f"  Class distribution:")
    for cls_name in class_names:
        cls_idx = class_to_idx[cls_name]
        count = (targets == cls_idx).sum()
        print(f"    {cls_name} ({cls_idx}): {count} samples")

    # Stratified split: train / (val + test)
    train_indices, temp_indices = train_test_split(
        indices, test_size=(1 - TRAIN_RATIO),
        stratify=targets, random_state=SEED
    )

    # Split temp into val / test
    val_relative_ratio = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_indices, test_indices = train_test_split(
        temp_indices, test_size=(1 - val_relative_ratio),
        stratify=targets[temp_indices], random_state=SEED
    )

    print(f"\n  Split sizes:")
    print(f"    Train: {len(train_indices)} ({TRAIN_RATIO*100:.0f}%)")
    print(f"    Val:   {len(val_indices)} ({VAL_RATIO*100:.0f}%)")
    print(f"    Test:  {len(test_indices)} ({TEST_RATIO*100:.0f}%)")

    # Create separate datasets with appropriate transforms
    train_dataset = datasets.ImageFolder(root=MEL_SPEC_DIR, transform=transform_dict["train"])
    val_dataset = datasets.ImageFolder(root=MEL_SPEC_DIR, transform=transform_dict["val"])
    test_dataset = datasets.ImageFolder(root=MEL_SPEC_DIR, transform=transform_dict["test"])

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)
    test_subset = Subset(test_dataset, test_indices)

    # Create DataLoaders
    train_loader = DataLoader(
        train_subset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )
    val_loader = DataLoader(
        val_subset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )
    test_loader = DataLoader(
        test_subset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )

    return train_loader, val_loader, test_loader, class_names, class_to_idx


if __name__ == "__main__":
    # Quick test
    train_loader, val_loader, test_loader, class_names, class_to_idx = get_dataloaders()
    batch = next(iter(train_loader))
    print(f"\nSample batch shape: {batch[0].shape}")
    print(f"Sample labels: {batch[1][:8]}")
