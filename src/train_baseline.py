"""
DendriViT - Day 1: Baseline ViT Training Script

This script trains a baseline Vision Transformer on medical imaging data
(MedMNIST) without any dendritic optimization. This establishes the
baseline performance and parameter count.

Usage:
    python src/train_baseline.py --dataset bloodmnist --epochs 20 --batch_size 32
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import wandb

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from datasets import get_dataloaders, get_num_classes
from models import (
    get_vit_model_and_processor,
    count_parameters,
    print_model_info,
    freeze_layers
)
from utils import (
    set_seed,
    get_device,
    train_one_epoch,
    evaluate,
    save_checkpoint,
    plot_training_curves,
    plot_confusion_matrix,
    save_results,
    EarlyStopping,
    setup_wandb,
    log_to_wandb,
    finish_wandb
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train baseline ViT on medical images")

    # Dataset arguments
    parser.add_argument("--dataset", type=str, default="bloodmnist",
                       choices=["bloodmnist", "pathmnist", "dermamnist", "octmnist",
                               "pneumoniamnist", "retinamnist", "breastmnist",
                               "chestmnist", "tissuemnist", "organamnist"],
                       help="MedMNIST dataset to use")

    # Model arguments
    parser.add_argument("--model_name", type=str, default="google/vit-base-patch16-224-in21k",
                       help="Hugging Face model identifier")
    parser.add_argument("--freeze_layers", type=int, default=0,
                       help="Number of layers to keep unfrozen (0 = train all)")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=20,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=3e-5,
                       help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                       help="Weight decay")
    parser.add_argument("--patience", type=int, default=5,
                       help="Early stopping patience")

    # Logging arguments
    parser.add_argument("--wandb", action="store_true",
                       help="Enable W&B logging")
    parser.add_argument("--wandb_project", type=str, default="dendrivit",
                       help="W&B project name")
    parser.add_argument("--run_name", type=str, default=None,
                       help="W&B run name")

    # Other arguments
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="DataLoader workers")
    parser.add_argument("--output_dir", type=str, default="outputs/baseline",
                       help="Output directory for checkpoints and results")

    return parser.parse_args()


def main():
    args = parse_args()

    # Setup
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Get number of classes
    num_classes = get_num_classes(args.dataset)
    print(f"Dataset: {args.dataset}, Classes: {num_classes}")

    # Load model and processor
    print(f"\nLoading model: {args.model_name}")
    model, processor = get_vit_model_and_processor(
        model_name=args.model_name,
        num_classes=num_classes,
        pretrained=True
    )

    # Optionally freeze layers
    if args.freeze_layers > 0:
        freeze_layers(model, num_unfrozen_layers=args.freeze_layers)
        print(f"Frozen all but {args.freeze_layers} layers")

    model = model.to(device)
    print_model_info(model, "Baseline ViT")

    # Load datasets
    print("\nLoading datasets...")
    train_loader, val_loader, test_loader = get_dataloaders(
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        processor=processor,
        num_workers=args.num_workers
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")

    # Setup optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # Loss function (CrossEntropyLoss is built into the model)
    criterion = nn.CrossEntropyLoss()

    # Early stopping
    early_stopping = EarlyStopping(patience=args.patience, mode='max')

    # Setup W&B
    if args.wandb:
        config = {
            "model_name": args.model_name,
            "dataset": args.dataset,
            "num_classes": num_classes,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "freeze_layers": args.freeze_layers,
            "total_params": count_parameters(model),
            "trainable_params": count_parameters(model, trainable_only=True),
            "model_type": "baseline",
        }
        run_name = args.run_name or f"baseline_{args.dataset}"
        setup_wandb(
            project=args.wandb_project,
            name=run_name,
            config=config,
            tags=["baseline", args.dataset]
        )
        wandb.log({"params": count_parameters(model)})

    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_accuracy': [],
        'val_accuracy': [],
    }

    best_val_acc = 0.0
    best_epoch = 0

    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 40)

        # Train
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device
        )

        # Evaluate
        val_metrics = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device
        )

        # Update scheduler
        scheduler.step()

        # Update history
        history['train_loss'].append(train_metrics['train_loss'])
        history['val_loss'].append(val_metrics['val_loss'])
        history['train_accuracy'].append(train_metrics['train_accuracy'])
        history['val_accuracy'].append(val_metrics['val_accuracy'])

        # Print metrics
        print(f"Train Loss: {train_metrics['train_loss']:.4f}, "
              f"Train Acc: {train_metrics['train_accuracy']:.4f}")
        print(f"Val Loss: {val_metrics['val_loss']:.4f}, "
              f"Val Acc: {val_metrics['val_accuracy']:.4f}, "
              f"Val F1: {val_metrics['val_f1']:.4f}")

        # Log to W&B
        if args.wandb:
            log_to_wandb({
                **train_metrics,
                **val_metrics,
                'learning_rate': scheduler.get_last_lr()[0],
                'epoch': epoch,
            })

        # Save best model
        if val_metrics['val_accuracy'] > best_val_acc:
            best_val_acc = val_metrics['val_accuracy']
            best_epoch = epoch
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=val_metrics,
                path=os.path.join(args.output_dir, 'best_model.pt'),
                scheduler=scheduler
            )
            print(f"  -> New best model saved! (Val Acc: {best_val_acc:.4f})")

        # Early stopping
        if early_stopping(val_metrics['val_accuracy']):
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Best Validation Accuracy: {best_val_acc:.4f} (Epoch {best_epoch})")

    # Load best model and evaluate on test set
    print("\nEvaluating best model on test set...")
    checkpoint = torch.load(os.path.join(args.output_dir, 'best_model.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])

    test_metrics = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        return_predictions=True
    )

    print(f"\nTest Results:")
    print(f"  Test Accuracy: {test_metrics['val_accuracy']:.4f}")
    print(f"  Test F1 Score: {test_metrics['val_f1']:.4f}")
    print(f"  Test Precision: {test_metrics['val_precision']:.4f}")
    print(f"  Test Recall: {test_metrics['val_recall']:.4f}")

    # Log final test metrics to W&B
    if args.wandb:
        wandb.log({
            'test_accuracy': test_metrics['val_accuracy'],
            'test_f1': test_metrics['val_f1'],
            'test_precision': test_metrics['val_precision'],
            'test_recall': test_metrics['val_recall'],
        })

    # Save plots
    print("\nSaving plots...")
    plot_training_curves(
        history,
        title=f"Baseline ViT Training - {args.dataset}",
        save_path=os.path.join(args.output_dir, 'training_curves.png')
    )

    plot_confusion_matrix(
        test_metrics['labels'],
        test_metrics['predictions'],
        title=f"Confusion Matrix - {args.dataset}",
        save_path=os.path.join(args.output_dir, 'confusion_matrix.png')
    )

    # Save results
    results = {
        'dataset': args.dataset,
        'model_name': args.model_name,
        'model_type': 'baseline',
        'total_params': count_parameters(model),
        'trainable_params': count_parameters(model, trainable_only=True),
        'best_val_accuracy': best_val_acc,
        'best_epoch': best_epoch,
        'test_accuracy': test_metrics['val_accuracy'],
        'test_f1': test_metrics['val_f1'],
        'test_precision': test_metrics['val_precision'],
        'test_recall': test_metrics['val_recall'],
        'history': history,
        'args': vars(args),
    }
    save_results(results, os.path.join(args.output_dir, 'results.json'))

    if args.wandb:
        # Log artifacts
        wandb.save(os.path.join(args.output_dir, 'best_model.pt'))
        wandb.save(os.path.join(args.output_dir, 'training_curves.png'))
        wandb.save(os.path.join(args.output_dir, 'confusion_matrix.png'))
        finish_wandb()

    print(f"\nAll outputs saved to: {args.output_dir}")
    print("\nBaseline training complete!")

    return results


if __name__ == "__main__":
    main()
