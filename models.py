"""
Transfer Learning Models for Mel Spectrogram Classification.

Provides factory functions for three pretrained architectures:
  1. ResNet50
  2. EfficientNet-B0
  3. MobileNetV2

Each model is modified to:
  - Use pretrained ImageNet weights
  - Freeze early layers (feature extraction)
  - Replace the final classifier head for NUM_CLASSES output
  - Optionally unfreeze layers for fine-tuning
"""

import torch
import torch.nn as nn
from torchvision import models

from config import NUM_CLASSES


def build_resnet50(num_classes=NUM_CLASSES, freeze_backbone=True):
    """
    Build a ResNet50 model with a custom classification head.

    Architecture changes:
      - Replace fc layer with: Dropout(0.5) → Linear(2048, 512) → ReLU → Dropout(0.3) → Linear(512, num_classes)

    Args:
        num_classes: Number of output classes.
        freeze_backbone: If True, freeze all backbone layers.

    Returns:
        Modified ResNet50 model.
    """
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace classifier head
    in_features = model.fc.in_features  # 2048
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )

    return model


def build_efficientnet_b0(num_classes=NUM_CLASSES, freeze_backbone=True):
    """
    Build an EfficientNet-B0 model with a custom classification head.

    Architecture changes:
      - Replace classifier with: Dropout(0.5) → Linear(1280, 512) → ReLU → Dropout(0.3) → Linear(512, num_classes)

    Args:
        num_classes: Number of output classes.
        freeze_backbone: If True, freeze all backbone layers.

    Returns:
        Modified EfficientNet-B0 model.
    """
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace classifier head
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )

    return model


def build_mobilenet_v2(num_classes=NUM_CLASSES, freeze_backbone=True):
    """
    Build a MobileNetV2 model with a custom classification head.

    Architecture changes:
      - Replace classifier with: Dropout(0.5) → Linear(1280, 512) → ReLU → Dropout(0.3) → Linear(512, num_classes)

    Args:
        num_classes: Number of output classes.
        freeze_backbone: If True, freeze all backbone layers.

    Returns:
        Modified MobileNetV2 model.
    """
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace classifier head
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )

    return model


def get_model(model_name, num_classes=NUM_CLASSES, freeze_backbone=True):
    """
    Factory function to get a model by name.

    Args:
        model_name: One of 'ResNet50', 'EfficientNet_B0', 'MobileNetV2'.
        num_classes: Number of output classes.
        freeze_backbone: If True, freeze backbone layers.

    Returns:
        PyTorch model.
    """
    builders = {
        "ResNet50": build_resnet50,
        "EfficientNet_B0": build_efficientnet_b0,
        "MobileNetV2": build_mobilenet_v2,
    }

    if model_name not in builders:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(builders.keys())}")

    model = builders[model_name](num_classes=num_classes, freeze_backbone=freeze_backbone)
    return model


def count_parameters(model):
    """
    Count total and trainable parameters in a model.

    Returns:
        (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def unfreeze_last_n_layers(model, model_name, n=2):
    """
    Unfreeze the last N layers/blocks of a model for fine-tuning.

    This enables gradual unfreezing strategy where deeper layers
    are fine-tuned while keeping early feature extractors frozen.

    Args:
        model: The PyTorch model.
        model_name: Name of the model architecture.
        n: Number of layer groups to unfreeze from the end.
    """
    if model_name == "ResNet50":
        # ResNet layers: conv1, bn1, layer1, layer2, layer3, layer4, fc
        layers = [model.layer4, model.layer3, model.layer2, model.layer1]
        for layer in layers[:n]:
            for param in layer.parameters():
                param.requires_grad = True

    elif model_name == "EfficientNet_B0":
        # EfficientNet features are in model.features (Sequential of blocks)
        blocks = list(model.features.children())
        for block in blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True

    elif model_name == "MobileNetV2":
        # MobileNet features are in model.features (Sequential of blocks)
        blocks = list(model.features.children())
        for block in blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True


if __name__ == "__main__":
    # Quick test: build all models and print parameter counts
    for name in ["ResNet50", "EfficientNet_B0", "MobileNetV2"]:
        model = get_model(name)
        total, trainable = count_parameters(model)
        print(f"{name}:")
        print(f"  Total params:     {total:>12,}")
        print(f"  Trainable params: {trainable:>12,}")
        print(f"  Frozen params:    {total - trainable:>12,}")
        print()
