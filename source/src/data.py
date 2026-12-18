"""Dataset loading, preprocessing and data augmentation."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

__all__ = ["GARBAGE_CLASSES", "build_transforms", "build_dataloaders"]

# Alphabetical order used by torchvision.datasets.ImageFolder.
GARBAGE_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(img_size: int = 224, train: bool = True,
                     randaugment: bool = False) -> transforms.Compose:
    """Preprocessing / augmentation pipeline.

    Train : RandomResizedCrop, horizontal flip, rotation, color jitter,
            optional RandAugment, ImageNet normalisation, random erasing.
    Test  : Resize(shorter side) + CenterCrop + normalisation.
    """
    if train:
        ops: List = [
            transforms.RandomResizedCrop(
                img_size, scale=(0.65, 1.0), ratio=(0.75, 1.333), antialias=True
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.25, contrast=0.25,
                                   saturation=0.25, hue=0.05),
        ]
        if randaugment:
            ops.append(transforms.RandAugment(num_ops=2, magnitude=7))
        ops.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                transforms.RandomErasing(p=0.15, value="random"),
            ]
        )
        return transforms.Compose(ops)

    resize_size = int(round(img_size / 0.875))
    return transforms.Compose(
        [
            transforms.Resize(resize_size, antialias=True),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _class_counts(dataset: datasets.ImageFolder) -> Dict[str, int]:
    counts = {name: 0 for name in dataset.classes}
    for _, label in dataset.samples:
        counts[dataset.classes[label]] += 1
    return counts


def build_dataloaders(
    data_root: str,
    batch_size: int = 64,
    num_workers: int = 4,
    img_size: int = 224,
    balanced_sampler: bool = False,
    randaugment: bool = False,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, List[str], Dict[str, int]]:
    """Create train/test loaders.

    Expected layout:
        data_root/train/<class>/*.jpg
        data_root/test/<class>/*.jpg
    """
    train_dir = os.path.join(data_root, "train")
    test_dir = os.path.join(data_root, "test")
    for split_dir in (train_dir, test_dir):
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Dataset directory not found: {split_dir}")

    train_set = datasets.ImageFolder(train_dir, transform=build_transforms(img_size, True, randaugment))
    test_set = datasets.ImageFolder(test_dir, transform=build_transforms(img_size, False))

    if train_set.classes != GARBAGE_CLASSES:
        raise ValueError(
            f"Unexpected classes {train_set.classes}, expected {GARBAGE_CLASSES}. "
            "Check the dataset folder structure."
        )
    if test_set.classes != train_set.classes:
        raise ValueError("Train/test class folders differ.")

    sampler = None
    shuffle = True
    if balanced_sampler:
        counts = _class_counts(train_set)
        class_weights = {i: 1.0 / counts[name] for i, name in enumerate(train_set.classes)}
        sample_weights = torch.tensor(
            [class_weights[label] for _, label in train_set.samples], dtype=torch.double
        )
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights),
                                        replacement=True)
        shuffle = False

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )

    counts = {
        "train": _class_counts(train_set),
        "test": _class_counts(test_set),
    }
    return train_loader, test_loader, train_set.classes, counts
