"""
predict.py
----------
Single-pair inference for the trained Siamese model.

Supports both file-path and PIL-image inputs so the same function
works from the CLI and from a Streamlit / web frontend.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image

from .model import SiameseNetwork
from .preprocess import clean_signature_image, pil_to_tensor


# Default threshold from the notebook (tuned on CEDAR)
DEFAULT_THRESHOLD = 1.4537371397018433


def predict_signature(
    model: SiameseNetwork,
    ref: str | Image.Image,
    test: str | Image.Image,
    device: torch.device,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """
    Decide whether *test* is a genuine or forged version of *ref*.

    Args:
        model:     Trained SiameseNetwork.
        ref:       Reference (genuine) signature – file path or PIL Image.
        test:      Test signature               – file path or PIL Image.
        device:    torch.device.
        threshold: Distance cut-off; pairs closer than this are genuine.

    Returns:
        Dict with keys:
            distance  (float)  – Euclidean distance between embeddings.
            is_genuine (bool)  – True if distance < threshold.
            verdict    (str)   – Human-readable result string.
    """
    model.eval()

    def _to_tensor(src: str | Image.Image) -> torch.Tensor:
        if isinstance(src, str):
            import numpy as np
            arr = clean_signature_image(src)
            return torch.tensor(arr).unsqueeze(0).unsqueeze(0).to(device)
        return pil_to_tensor(src).to(device)

    ref_tensor  = _to_tensor(ref)
    test_tensor = _to_tensor(test)

    with torch.no_grad():
        out1, out2 = model(ref_tensor, test_tensor)
        distance   = F.pairwise_distance(out1, out2).item()

    is_genuine = distance < threshold
    verdict    = "✅ Genuine" if is_genuine else "❌ Forged"

    print(f"Distance : {distance:.4f}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Verdict  : {verdict}")

    return {"distance": distance, "is_genuine": is_genuine, "verdict": verdict}
