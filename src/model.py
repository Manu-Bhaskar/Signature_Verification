"""
model.py
--------
Siamese Network architecture and Contrastive Loss for signature verification.

The CNN backbone mirrors the original paper:
  "SigNet: Convolutional Siamese Network for Writer-Independent Offline
   Signature Verification" (Dey et al., 2017).

Input images are expected to be 105×105 greyscale tensors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseNetwork(nn.Module):
    """
    Twin-branch Siamese CNN.

    Both branches share identical weights (forward_once).
    The forward pass returns the two embedding vectors; distance
    computation and decision are left to the caller so that the
    same model can be used for training (ContrastiveLoss) and
    inference (predict.py).
    """

    def __init__(self) -> None:
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=10),   # 105 → 96
            nn.ReLU(),
            nn.MaxPool2d(2),                     # 96  → 48

            nn.Conv2d(64, 128, kernel_size=7),   # 48  → 42
            nn.ReLU(),
            nn.MaxPool2d(2),                     # 42  → 21

            nn.Conv2d(128, 128, kernel_size=4),  # 21  → 18
            nn.ReLU(),
            nn.MaxPool2d(2),                     # 18  → 9  (but 18//2 = 9)

            nn.Conv2d(128, 256, kernel_size=4),  # 9   → 6
            nn.ReLU(),
        )

        self.fc = nn.Sequential(
            nn.Linear(256 * 6 * 6, 4096),
            nn.Sigmoid(),
        )

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_once(x1), self.forward_once(x2)


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss (Hadsell et al., 2006).

    label = 0  →  pair is genuine  (embeddings should be close)
    label = 1  →  pair is a forgery (embeddings should be > margin apart)

    Args:
        margin: Minimum desired distance between negative pairs.
    """

    def __init__(self, margin: float = 2.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(
        self,
        output1: torch.Tensor,
        output2: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        dist = F.pairwise_distance(output1, output2)
        loss = torch.mean(
            (1 - label) * dist.pow(2)
            + label * torch.clamp(self.margin - dist, min=0).pow(2)
        )
        return loss
