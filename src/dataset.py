"""
EMNIST Dataset Module for AirWrite CV.
Fixes default EMNIST 90° counter-clockwise rotation and horizontal flip quirks,
applies training data augmentations, and returns PyTorch DataLoaders.
"""

from typing import Tuple
from PIL import Image
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from .config import MODEL_CONFIG


def fix_emnist_orientation(img: Image.Image) -> Image.Image:
    """
    Fix default EMNIST image orientation quirk.
    EMNIST raw PIL images are rotated 90° counter-clockwise and mirrored by default.

    :param img: Input PIL Image.
    :return: Correctly oriented PIL Image.
    """
    return img.rotate(-90).transpose(Image.FLIP_LEFT_RIGHT)


class EMNISTDataModule:
    """
    Data manager for EMNIST Balanced dataset handling download, preprocessing,
    and DataLoader generation.
    """

    def __init__(self, root_dir: str = "data", batch_size: int = 128) -> None:
        """
        Initialize data module parameters.

        :param root_dir: Root directory for caching raw EMNIST dataset files.
        :param batch_size: DataLoader mini-batch size.
        """
        self.root_dir = root_dir
        self.batch_size = batch_size

        # Augmentation pipeline for training
        self.train_transform = transforms.Compose(
            [
                transforms.Lambda(fix_emnist_orientation),
                transforms.RandomRotation(12),
                transforms.ToTensor(),  # Converts PIL [0, 255] to float32 [0.0, 1.0]
            ]
        )

        # Clean pipeline for validation and testing
        self.eval_transform = transforms.Compose(
            [
                transforms.Lambda(fix_emnist_orientation),
                transforms.ToTensor(),
            ]
        )

    def get_data_loaders(
        self, num_workers: int = 0
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Download and create train (80%), validation (20%), and test DataLoaders.

        :param num_workers: Subprocess workers for data loading.
        :return: Tuple (train_loader, val_loader, test_loader).
        """
        # Download EMNIST Balanced split (112,800 train samples, 18,800 test samples)
        full_train_dataset = datasets.EMNIST(
            root=self.root_dir,
            split="balanced",
            train=True,
            download=True,
            transform=self.train_transform,
        )

        test_dataset = datasets.EMNIST(
            root=self.root_dir,
            split="balanced",
            train=False,
            download=True,
            transform=self.eval_transform,
        )

        # Split full train dataset into 80% train (90,240 samples) and 20% val (22,560 samples)
        total_train_len = len(full_train_dataset)
        val_len = int(total_train_len * 0.2)
        train_len = total_train_len - val_len

        train_set, val_set = random_split(
            full_train_dataset,
            [train_len, val_len],
            generator=torch.Generator().manual_seed(42),
        )

        train_loader = DataLoader(
            train_set, batch_size=self.batch_size, shuffle=True, num_workers=num_workers
        )
        val_loader = DataLoader(
            val_set, batch_size=self.batch_size, shuffle=False, num_workers=num_workers
        )
        test_loader = DataLoader(
            test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers
        )

        return train_loader, val_loader, test_loader
