"""
train.py
--------
Training utilities for the Siamese signature verification model.
"""

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .model import SiameseNetwork, ContrastiveLoss


def train_model(
    model: SiameseNetwork,
    dataloader: DataLoader,
    criterion: ContrastiveLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 10,
) -> list[float]:
    """
    Run the training loop.

    Args:
        model:      SiameseNetwork instance (already on device).
        dataloader: Training DataLoader.
        criterion:  ContrastiveLoss instance.
        optimizer:  Any torch optimizer.
        device:     torch.device ('cuda' or 'cpu').
        epochs:     Number of full passes over the dataset.

    Returns:
        List of mean losses, one entry per epoch.
    """
    model.train()
    epoch_losses: list[float] = []

    for epoch in range(epochs):
        total_loss = 0.0

        for img1, img2, label in tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}"):
            img1   = img1.to(device)
            img2   = img2.to(device)
            label  = label.to(device)

            optimizer.zero_grad()
            out1, out2 = model(img1, img2)
            loss = criterion(out1, out2, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        mean_loss = total_loss / len(dataloader)
        epoch_losses.append(mean_loss)
        print(f"Epoch {epoch + 1}/{epochs}  |  Loss: {mean_loss:.4f}")

    return epoch_losses
