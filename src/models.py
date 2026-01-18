"""
DendriViT - Model definitions and utilities.

Provides ViT model creation, loading, and configuration utilities.
Supports both baseline ViT and compressed variants.
"""

import torch
import torch.nn as nn
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    ViTConfig
)
from typing import Tuple, Optional, Dict, Any


def get_vit_model_and_processor(
    model_name: str = "google/vit-base-patch16-224-in21k",
    num_classes: int = 8,
    pretrained: bool = True
) -> Tuple[ViTForImageClassification, ViTImageProcessor]:
    """
    Load a pretrained ViT model and its image processor.

    Args:
        model_name: Hugging Face model identifier
        num_classes: Number of output classes
        pretrained: Whether to load pretrained weights

    Returns:
        Tuple of (model, processor)
    """
    processor = ViTImageProcessor.from_pretrained(model_name)

    if pretrained:
        model = ViTForImageClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
    else:
        config = ViTConfig.from_pretrained(model_name)
        config.num_labels = num_classes
        model = ViTForImageClassification(config)

    return model, processor


def get_compressed_vit(
    num_classes: int = 8,
    num_hidden_layers: int = 6,
    hidden_size: int = 384,
    num_attention_heads: int = 6,
    intermediate_size: int = 1536,
    image_size: int = 224,
    patch_size: int = 16
) -> Tuple[ViTForImageClassification, ViTImageProcessor]:
    """
    Create a compressed ViT model with fewer layers and smaller dimensions.

    Args:
        num_classes: Number of output classes
        num_hidden_layers: Number of transformer layers (default ViT-Base has 12)
        hidden_size: Hidden dimension size (default ViT-Base has 768)
        num_attention_heads: Number of attention heads (default ViT-Base has 12)
        intermediate_size: MLP intermediate size (default ViT-Base has 3072)
        image_size: Input image size
        patch_size: Patch size for ViT

    Returns:
        Tuple of (compressed_model, processor)
    """

    # Create custom config for compressed model
    config = ViTConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        image_size=image_size,
        patch_size=patch_size,
        num_labels=num_classes,
    )

    model = ViTForImageClassification(config)

    # Use standard ViT processor (image preprocessing doesn't change)
    processor = ViTImageProcessor.from_pretrained(
        "google/vit-base-patch16-224-in21k"
    )

    return model, processor


def freeze_layers(model: ViTForImageClassification, num_unfrozen_layers: int = 4):
    """
    Freeze all layers except the last `num_unfrozen_layers` transformer blocks.

    This is useful for fine-tuning with limited compute or data.

    Args:
        model: ViT model to modify
        num_unfrozen_layers: Number of top layers to keep trainable
    """
    # Freeze embeddings
    for param in model.vit.embeddings.parameters():
        param.requires_grad = False

    # Freeze encoder layers except the last few
    total_layers = len(model.vit.encoder.layer)
    freeze_until = total_layers - num_unfrozen_layers

    for idx, layer in enumerate(model.vit.encoder.layer):
        if idx < freeze_until:
            for param in layer.parameters():
                param.requires_grad = False
        else:
            for param in layer.parameters():
                param.requires_grad = True

    # Keep classifier head trainable
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_all_layers(model: ViTForImageClassification):
    """Unfreeze all layers in the model."""
    for param in model.parameters():
        param.requires_grad = True


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """
    Count the number of parameters in a model.

    Args:
        model: PyTorch model
        trainable_only: If True, count only trainable parameters

    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def get_model_size_mb(model: nn.Module) -> float:
    """Get model size in megabytes."""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb


def get_model_info(model: nn.Module, model_name: str = "model") -> Dict[str, Any]:
    """
    Get comprehensive model information.

    Args:
        model: PyTorch model
        model_name: Name identifier for the model

    Returns:
        Dictionary with model statistics
    """
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)
    size_mb = get_model_size_mb(model)

    info = {
        "model_name": model_name,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": total_params - trainable_params,
        "size_mb": size_mb,
        "trainable_ratio": trainable_params / total_params if total_params > 0 else 0,
    }

    return info


def print_model_info(model: nn.Module, model_name: str = "model"):
    """Print model information in a formatted way."""
    info = get_model_info(model, model_name)

    print(f"\n{'=' * 50}")
    print(f"Model: {info['model_name']}")
    print(f"{'=' * 50}")
    print(f"Total Parameters:     {info['total_parameters']:,}")
    print(f"Trainable Parameters: {info['trainable_parameters']:,}")
    print(f"Frozen Parameters:    {info['frozen_parameters']:,}")
    print(f"Model Size:           {info['size_mb']:.2f} MB")
    print(f"Trainable Ratio:      {info['trainable_ratio']:.2%}")
    print(f"{'=' * 50}\n")


# Predefined compression levels
COMPRESSION_CONFIGS = {
    "baseline": {  # ~86M params (ViT-Base)
        "num_hidden_layers": 12,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
    },
    "small": {  # ~22M params (ViT-Small equivalent)
        "num_hidden_layers": 12,
        "hidden_size": 384,
        "num_attention_heads": 6,
        "intermediate_size": 1536,
    },
    "tiny": {  # ~5.7M params (ViT-Tiny equivalent)
        "num_hidden_layers": 12,
        "hidden_size": 192,
        "num_attention_heads": 3,
        "intermediate_size": 768,
    },
    "compressed_25": {  # Target ~25% of baseline
        "num_hidden_layers": 6,
        "hidden_size": 384,
        "num_attention_heads": 6,
        "intermediate_size": 1536,
    },
    "compressed_15": {  # Target ~15% of baseline
        "num_hidden_layers": 4,
        "hidden_size": 256,
        "num_attention_heads": 4,
        "intermediate_size": 1024,
    },
}


def get_model_by_compression(
    compression_level: str = "baseline",
    num_classes: int = 8,
    pretrained: bool = True
) -> Tuple[ViTForImageClassification, ViTImageProcessor]:
    """
    Get a model based on predefined compression level.

    Args:
        compression_level: One of 'baseline', 'small', 'tiny', 'compressed_25', 'compressed_15'
        num_classes: Number of output classes
        pretrained: Whether to load pretrained weights (only for baseline)

    Returns:
        Tuple of (model, processor)
    """
    if compression_level not in COMPRESSION_CONFIGS:
        raise ValueError(f"Unknown compression level: {compression_level}. "
                        f"Choose from: {list(COMPRESSION_CONFIGS.keys())}")

    config = COMPRESSION_CONFIGS[compression_level]

    if compression_level == "baseline" and pretrained:
        return get_vit_model_and_processor(
            model_name="google/vit-base-patch16-224-in21k",
            num_classes=num_classes,
            pretrained=True
        )
    else:
        return get_compressed_vit(
            num_classes=num_classes,
            **config
        )


if __name__ == "__main__":
    # Test model creation
    print("Testing model creation...")

    # Test baseline model
    baseline_model, processor = get_vit_model_and_processor(num_classes=8)
    print_model_info(baseline_model, "ViT-Base (Baseline)")

    # Test compressed models
    for level in ['small', 'tiny', 'compressed_25', 'compressed_15']:
        model, _ = get_model_by_compression(level, num_classes=8, pretrained=False)
        print_model_info(model, f"ViT-{level}")

    # Test layer freezing
    print("\nTesting layer freezing...")
    freeze_layers(baseline_model, num_unfrozen_layers=4)
    print_model_info(baseline_model, "ViT-Base (4 layers unfrozen)")

    print("Model creation tests passed!")
