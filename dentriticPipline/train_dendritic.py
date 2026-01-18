import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import wandb

from transformers import ViTImageProcessor

from config import dendrite_config
from data_loader import load_medical_imaging_dataset, create_dataloaders
from models import create_dendritic_vit, freeze_vit_layers
from utils import set_seed, count_parameters, save_checkpoint
from perforatedai import globals_perforatedai as GPA


def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch in tqdm(dataloader, desc="Dendritic train"):
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(pixel_values=pixel_values, labels=labels)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(dataloader), 100.0 * correct / total


@torch.no_grad()
def eval_epoch(model, dataloader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for batch in dataloader:
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(pixel_values=pixel_values, labels=labels)
        total_loss += outputs.loss.item()
        preds = outputs.logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(dataloader), 100.0 * correct / total


def main():
    set_seed(dendrite_config.SEED)

    wandb.init(
        project=dendrite_config.WANDB_PROJECT,
        name="vit-dendritic-medical",
        config=dendrite_config.__dict__,
    )

    print("[DENDRIVIT] Loading dataset...")
    dataset = load_medical_imaging_dataset()
    processor = ViTImageProcessor.from_pretrained(dendrite_config.MODEL_NAME)
    loaders = create_dataloaders(dataset, processor, dendrite_config.BATCH_SIZE)

    print("[DENDRIVIT] Building dendritic ViT...")
    model = create_dendritic_vit(
        dendrite_config.MODEL_NAME,
        dendrite_config.NUM_CLASSES,
        dendrite_config,
    ).to(dendrite_config.DEVICE)

    freeze_vit_layers(model, dendrite_config.FREEZE_LAYERS)

    # Let Perforated AI configure optimizer
    GPA.pai_tracker.setOptimizer(optim.AdamW)
    optimizer, scheduler = GPA.pai_tracker.setup_optimizer(
        model,
        optimizer_params={
            "lr": dendrite_config.LEARNING_RATE,
            "weight_decay": dendrite_config.WEIGHT_DECAY,
        },
    )

    best_val_acc = 0.0

    for epoch in range(dendrite_config.NUM_EPOCHS):
        # Check / trigger growth events
        growth_info = GPA.pai_tracker.check_dendrite_growth(epoch)
        growing = growth_info.get("growing", False)

        train_loss, train_acc = train_epoch(
            model, loaders["train"], optimizer, dendrite_config.DEVICE
        )

        if "validation" in loaders:
            val_loss, val_acc = eval_epoch(
                model, loaders["validation"], dendrite_config.DEVICE
            )
        else:
            val_loss, val_acc = train_loss, train_acc

        current_params = count_parameters(model)

        wandb.log(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "model_params": current_params,
                "dendrite_growing": growing,
            }
        )

        print(
            f"[Epoch {epoch+1}] "
            f"train_acc={train_acc:.2f}%, val_acc={val_acc:.2f}%, "
            f"params={current_params:,}, growing={growing}"
        )

        # Scheduler is usually ReduceLROnPlateau inside tracker
        if scheduler is not None:
            scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model,
                optimizer,
                epoch,
                best_val_acc,
                "models/dendritic_best.pt",
            )

    print(f"[DENDRIVIT] Done. Best val_acc={best_val_acc:.2f}%")
    wandb.finish()


if __name__ == "__main__":
    main()
