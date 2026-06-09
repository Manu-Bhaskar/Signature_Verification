"""
preprocess.py
-------------
Image cleaning and preprocessing utilities for signature images.
"""

import cv2
import numpy as np
import torch
from PIL import Image


def clean_signature_image(img_path: str, size: tuple = (105, 105)) -> np.ndarray:
    """
    Load a signature image from disk, denoise, binarise, and resize.

    Args:
        img_path: Path to the image file.
        size: Target (width, height) in pixels.

    Returns:
        Float32 numpy array in [0, 1] with shape (H, W).
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")
    img = cv2.GaussianBlur(img, (3, 3), 0)
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    img = cv2.resize(img, size)
    return img.astype(np.float32) / 255.0


def pil_to_tensor(pil_image: Image.Image, size: tuple = (105, 105)) -> torch.Tensor:
    """
    Convert an already-opened PIL image to a model-ready tensor.

    Useful for web / GUI workflows where the image lives in memory
    rather than on disk.

    Args:
        pil_image: A PIL Image (any mode; converted to greyscale internally).
        size: Target (width, height) in pixels.

    Returns:
        Float32 tensor of shape (1, 1, H, W) ready for the model.
    """
    img = np.array(pil_image.convert("L"), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    img = cv2.resize(img, size)
    tensor = torch.tensor(img.astype(np.float32) / 255.0)
    return tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
