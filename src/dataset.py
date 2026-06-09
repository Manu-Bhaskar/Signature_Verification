"""
dataset.py
----------
PyTorch Dataset for the CEDAR offline signature dataset.

Expected directory layout
--------------------------
<base_dir>/
  <subject_id>/
    original_<id>_<idx>.png   (genuine signatures)
    forgeries_<id>_<idx>.png  (skilled forgeries)

Positive pairs  (label = 0) : original vs original  → same writer
Negative pairs  (label = 1) : original vs forgery   → different writer
"""

import os
import torch
from torch.utils.data import Dataset
from .preprocess import clean_signature_image


class CEDARSiameseDataset(Dataset):
    """
    Builds all positive (genuine-genuine) and negative (genuine-forgery) pairs
    from a CEDAR-style directory tree.

    Args:
        base_dir: Root path containing one sub-folder per subject.
    """

    def __init__(self, base_dir: str, max_pairs_per_subject: int = None) -> None:
        self.pairs: list[tuple[str, str]] = []
        self.labels: list[float] = []

        for subject in sorted(os.listdir(base_dir)):
            subject_path = os.path.join(base_dir, subject)
            if not os.path.isdir(subject_path):
                continue

            originals = sorted(
                os.path.join(subject_path, f)
                for f in os.listdir(subject_path)
                if "original" in f
            )
            forgeries = sorted(
                os.path.join(subject_path, f)
                for f in os.listdir(subject_path)
                if "forgeries" in f
            )

            # Positive pairs (genuine vs genuine)
            pos_pairs = [
                (originals[i], originals[j])
                for i in range(len(originals))
                for j in range(i + 1, len(originals))
            ]
            if max_pairs_per_subject:
                pos_pairs = pos_pairs[:max_pairs_per_subject]
            for p in pos_pairs:
                self.pairs.append(p)
                self.labels.append(0.0)

            # Negative pairs (genuine vs forgery)
            neg_pairs = [(o, f) for o in originals for f in forgeries]
            if max_pairs_per_subject:
                neg_pairs = neg_pairs[:max_pairs_per_subject]
            for p in neg_pairs:
                self.pairs.append(p)
                self.labels.append(1.0)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img1_path, img2_path = self.pairs[idx]
        label = self.labels[idx]

        img1 = torch.tensor(clean_signature_image(img1_path)).unsqueeze(0)
        img2 = torch.tensor(clean_signature_image(img2_path)).unsqueeze(0)
        label = torch.tensor(label, dtype=torch.float32)

        return img1, img2, label
