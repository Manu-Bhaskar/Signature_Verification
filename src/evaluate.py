"""
evaluate.py
-----------
Model evaluation: ROC-AUC, accuracy, and optimal threshold selection.
"""

import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from .model import SiameseNetwork


def find_best_threshold(distances: list[float], labels: list[float]) -> float:
    """
    Locate the decision threshold that maximises (TPR - FPR) on the ROC curve.

    Args:
        distances: Euclidean distances between embedding pairs.
        labels:    Ground-truth labels (0 = genuine, 1 = forgery).

    Returns:
        Optimal threshold value.
    """
    fpr, tpr, thresholds = roc_curve(labels, distances)
    best_idx = int(np.argmax(tpr - fpr))
    return float(thresholds[best_idx])


def evaluate_model(
    model: SiameseNetwork,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float | None = None,
    results_path="results.json",
) -> dict:
    """
    Evaluate the model on a dataloader.

    If *threshold* is None the optimal threshold is found automatically
    via ROC analysis (useful after training; set explicitly for deployment).

    Args:
        model:      Trained SiameseNetwork (already on device).
        dataloader: Evaluation DataLoader.
        device:     torch.device.
        threshold:  Decision boundary distance.  None → auto-select.

    Returns:
        Dict with keys: auc, accuracy, threshold, distances, labels.
    """
    model.eval()
    all_labels:    list[float] = []
    all_distances: list[float] = []

    with torch.no_grad():
        for img1, img2, label in tqdm(dataloader, desc="Evaluating"):
            img1 = img1.to(device)
            img2 = img2.to(device)
            out1, out2 = model(img1, img2)
            dist = F.pairwise_distance(out1, out2).cpu().numpy()
            all_distances.extend(dist.tolist())
            all_labels.extend(label.numpy().tolist())

    if threshold is None:
        threshold = find_best_threshold(all_distances, all_labels)

    auc   = roc_auc_score(all_labels, all_distances)
    preds = [1 if d > threshold else 0 for d in all_distances]
    acc   = accuracy_score(all_labels, preds)

    print(f"ROC-AUC : {auc:.4f}")
    print(f"Accuracy: {acc:.4f}  (threshold = {threshold:.6f})")

    output = {
        "auc":       auc,
        "accuracy":  acc,
        "threshold": threshold,
        "distances": all_distances,
        "labels":    all_labels,
    }

    if results_path:
        with open(results_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"Results saved to {results_path}")

    return output
