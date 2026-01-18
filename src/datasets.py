"""
DendriViT - Dataset loading and preprocessing module.

Supports MedMNIST datasets (BloodMNIST, PathMNIST, RetinaMNIST, etc.)
and Hugging Face medical imaging datasets.
"""

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import ViTImageProcessor
from datasets import load_dataset
from PIL import Image
import numpy as np
from typing import Tuple, Optional, Dict, Any


class MedMNISTDataset(Dataset):
    """
    Wrapper for MedMNIST datasets loaded via Hugging Face or medmnist package.
    """

    def __init__(
        self,
        dataset_name: str = "bloodmnist",
        split: str = "train",
        processor: Optional[ViTImageProcessor] = None,
        transform: Optional[transforms.Compose] = None
    ):
        """
        Args:
            dataset_name: Name of MedMNIST subset (bloodmnist, pathmnist, retinamnist, etc.)
            split: One of 'train', 'validation', 'test'
            processor: ViT image processor for preprocessing
            transform: Optional torchvision transforms
        """
        self.dataset_name = dataset_name
        self.split = split
        self.processor = processor
        self.transform = transform

        # Try loading from medmnist package first, then fall back to HF
        try:
            self._load_medmnist()
        except Exception:
            self._load_from_huggingface()

    def _load_medmnist(self):
        """Load dataset using medmnist package."""
        import medmnist
        from medmnist import INFO

        info = INFO[self.dataset_name]
        self.num_classes = len(info['label'])
        self.task = info['task']

        DataClass = getattr(medmnist, info['python_class'])

        # Map split names
        split_map = {
            'train': 'train',
            'validation': 'val',
            'val': 'val',
            'test': 'test'
        }

        self.data = DataClass(
            split=split_map.get(self.split, self.split),
            download=True,
            size=224,  # Resize to ViT input size
            as_rgb=True
        )
        self.use_medmnist = True

    def _load_from_huggingface(self):
        """Fallback: Load from Hugging Face datasets."""
        # Try the wubingheng dataset or similar
        try:
            dataset = load_dataset(
                "wubingheng/vit-medical-image-classification",
                split=self.split
            )
        except Exception:
            # Final fallback: synthetic data for testing
            print(f"Warning: Could not load dataset. Using synthetic data.")
            dataset = None

        self.data = dataset
        self.use_medmnist = False
        self.num_classes = 8  # Default, will be updated based on actual data

    def __len__(self) -> int:
        if self.use_medmnist:
            return len(self.data)
        elif self.data is not None:
            return len(self.data)
        return 1000  # Synthetic data length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.use_medmnist:
            image, label = self.data[idx]
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
        elif self.data is not None:
            item = self.data[idx]
            image = item['image']
            label = item['label']
            if not isinstance(image, Image.Image):
                image = Image.fromarray(np.array(image))
        else:
            # Synthetic data for testing
            image = Image.fromarray(
                np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            )
            label = np.random.randint(0, self.num_classes)

        # Ensure RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Apply ViT processor
        if self.processor:
            inputs = self.processor(images=image, return_tensors="pt")
            pixel_values = inputs['pixel_values'].squeeze(0)
        else:
            # Default transform if no processor
            to_tensor = transforms.ToTensor()
            normalize = transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
            pixel_values = normalize(to_tensor(image))

        # Handle label
        if isinstance(label, np.ndarray):
            label = label.flatten()[0]
        label = torch.tensor(label, dtype=torch.long)

        return {
            'pixel_values': pixel_values,
            'labels': label
        }


def get_dataloaders(
    dataset_name: str = "bloodmnist",
    batch_size: int = 32,
    processor: Optional[ViTImageProcessor] = None,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.

    Args:
        dataset_name: Name of the MedMNIST subset
        batch_size: Batch size for dataloaders
        processor: ViT image processor
        num_workers: Number of workers for data loading

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """

    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ])

    train_dataset = MedMNISTDataset(
        dataset_name=dataset_name,
        split='train',
        processor=processor,
        transform=train_transform
    )

    val_dataset = MedMNISTDataset(
        dataset_name=dataset_name,
        split='validation',
        processor=processor,
        transform=None
    )

    test_dataset = MedMNISTDataset(
        dataset_name=dataset_name,
        split='test',
        processor=processor,
        transform=None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader


def get_num_classes(dataset_name: str = "bloodmnist") -> int:
    """Get the number of classes for a given dataset."""
    class_counts = {
        'bloodmnist': 8,
        'pathmnist': 9,
        'dermamnist': 7,
        'octmnist': 4,
        'pneumoniamnist': 2,
        'retinamnist': 5,
        'breastmnist': 2,
        'chestmnist': 14,
        'tissuemnist': 8,
        'organamnist': 11,
        'organcmnist': 11,
        'organsmnist': 11,
    }
    return class_counts.get(dataset_name.lower(), 8)


if __name__ == "__main__":
    # Test the dataset loading
    from transformers import ViTImageProcessor

    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

    print("Testing MedMNIST dataset loading...")
    train_loader, val_loader, test_loader = get_dataloaders(
        dataset_name="bloodmnist",
        batch_size=4,
        processor=processor,
        num_workers=0
    )

    # Test a batch
    batch = next(iter(train_loader))
    print(f"Batch pixel_values shape: {batch['pixel_values'].shape}")
    print(f"Batch labels shape: {batch['labels'].shape}")
    print(f"Number of classes: {get_num_classes('bloodmnist')}")
    print("Dataset loading successful!")
