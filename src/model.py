"""
Lightweight Convolutional Neural Network for EMNIST Character Recognition.
"""

import torch
import torch.nn as nn

from .config import MODEL_CONFIG


class SimpleCharCNN(nn.Module):
    """
    3-Block Convolutional Neural Network (~165k parameters) designed for
    fast real-time EMNIST character classification.
    """

    def __init__(self, num_classes: int = MODEL_CONFIG["num_classes"]) -> None:
        """
        Initialize CNN layers and classification head.

        :param num_classes: Total target classes (default: 47 for EMNIST Balanced).
        """
        super().__init__()

        # Conv Block 1: (1, 28, 28) -> (32, 14, 14)
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # Conv Block 2: (32, 14, 14) -> (64, 7, 7)
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # Conv Block 3: (64, 7, 7) -> (128, 4, 4)
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # Dense Classifier Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        :param x: Input tensor (B, 1, 28, 28) float32 [0.0, 1.0].
        :return: Raw logits tensor (B, 47).
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        logits = self.classifier(x)
        return logits
