import torch
from transformers import ViTForImageClassification
from perforatedai import globals_perforatedai as GPA, utils_perforatedai as UPA

from utils import count_parameters


def create_dendritic_vit(model_name: str, num_labels: int, config) -> ViTForImageClassification:
    """Create a ViT, inject artificial dendrites, configure growth."""
    print(f"[DENDRIVIT] Loading base ViT: {model_name}")
    model = ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )

    base_params = count_parameters(model)
    print(f"[DENDRIVIT] Baseline params: {base_params:,}")

    # ---- Core dendritic injection (Perforated AI) ----
    print("[DENDRIVIT] Injecting artificial dendrites...")
    model = UPA.initialize_pai(model)

    GPA.pai_tracker.set_dendrite_params(
        cycle_limit=config.DENDRITE_CYCLE_LIMIT,
        pruning_rate=config.PRUNING_RATE,
        dendritic_depth=config.DENDRITIC_DEPTH,
    )

    print(
        f"[DENDRIVIT] Dendrite config -> "
        f"cycles={config.DENDRITE_CYCLE_LIMIT}, "
        f"depth={config.DENDRITIC_DEPTH}, "
        f"prune={config.PRUNING_RATE:.2f}"
    )
    return model


def freeze_vit_layers(model: ViTForImageClassification, num_frozen_blocks: int):
    """Freeze early encoder blocks; train only last blocks + classifier + dendrites."""
    # Freeze everything
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze last N transformer blocks
    total_blocks = len(model.vit.encoder.layer)
    start = max(0, total_blocks - num_frozen_blocks)
    for i in range(start, total_blocks):
        for p in model.vit.encoder.layer[i].parameters():
            p.requires_grad = True

    # Always train classifier head
    for p in model.classifier.parameters():
        p.requires_grad = True

    trainable = count_parameters(model)
    print(
        f"[DENDRIVIT] Trainable params after freezing: "
        f"{trainable:,} "
        f"({100.0 * trainable / count_parameters(model):.1f}% trainable)"
    )
