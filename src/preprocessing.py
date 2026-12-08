"""Torch-free image preprocessing shared by ALL datasets (APTOS, IDRiD, MESSIDOR-2).

Using one function for every dataset guarantees the external datasets go through
exactly the same pipeline as the training data.
"""
import cv2
import numpy as np


def crop_black_borders(img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Crop the dark background around the circular fundus region."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.sum() < 0.05 * mask.size:  # almost everything is dark: leave image untouched
        return img
    ys, xs = np.where(mask)
    return img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def pad_to_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if h == w:
        return img
    s = max(h, w)
    top = (s - h) // 2
    left = (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def ben_graham(img: np.ndarray, sigma_frac: float = 0.03) -> np.ndarray:
    """Ben Graham's local-contrast enhancement (Kaggle DR 2015 winner)."""
    sigma = max(1.0, img.shape[0] * sigma_frac)
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 4, blur, -4, 128)


def load_fundus(path, image_size: int = 320, crop: bool = True, use_ben_graham: bool = False) -> np.ndarray:
    """Load -> RGB -> crop borders -> pad square -> resize. Returns uint8 HxWx3."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Could not read image: {path}")
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if crop:
        img = crop_black_borders(img)
    img = pad_to_square(img)
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    if use_ben_graham:
        img = ben_graham(img)
    return img


def load_fundus_from_cfg(path, cfg: dict) -> np.ndarray:
    p = cfg["preprocessing"]
    return load_fundus(path, p["image_size"], p["crop_black_borders"], p["ben_graham"])
