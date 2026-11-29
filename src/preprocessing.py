"""
ECG Signal & Image Preprocessing Module
Course: Advanced Neural Network Architectures (2307411T)

Handles:
1. 1D ECG Signal windowing (360 samples), padding/truncation, and normalization.
2. 2D ECG Image Computer Vision trace extraction (red grid removal, ink segmentation, centerline tracking).
3. Signal quality assessment (clipping, flatline, missing value check).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image


def prepare_signal_input(
    signal: Union[np.ndarray, List[float]], 
    target_length: int = 360
) -> np.ndarray:
    """Standardize 1D ECG signal into shape (1, target_length, 1).
    
    Accepts: (L,), (L, C), (B, L), or (B, L, C)
    Returns: float32 ndarray of shape (B, target_length, 1)
    """
    arr = np.asarray(signal, dtype=np.float32)

    # Flatten extra dimensions if single sequence
    if arr.ndim == 1:
        arr = arr.reshape(1, -1, 1)
    elif arr.ndim == 2:
        if arr.shape[0] == 1 or arr.shape[1] == 1:
            arr = arr.reshape(1, -1, 1)
        else:
            arr = arr[:, :, np.newaxis]
    elif arr.ndim == 3 and arr.shape[-1] != 1:
        # Take first lead if multichannel
        arr = arr[:, :, :1]

    batch_size, length, channels = arr.shape

    # Truncate or zero-pad along time dimension
    if length > target_length:
        # Center-crop around the middle R-peak if possible
        start = (length - target_length) // 2
        arr = arr[:, start : start + target_length, :]
    elif length < target_length:
        pad_total = target_length - length
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        arr = np.pad(arr, ((0, 0), (pad_left, pad_right), (0, 0)), mode="constant", constant_values=0.0)

    # Z-score normalization per sample
    mean = np.mean(arr, axis=1, keepdims=True)
    std = np.std(arr, axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    normalized = (arr - mean) / std

    return normalized.astype(np.float32)


def extract_signal_from_image(pil_img_rgb: Image.Image, target_length: int = 360) -> np.ndarray:
    """Extract a 1D ECG waveform vector from a scanned or photographed 12-lead ECG image.
    
    Uses Computer Vision:
    1. Grid line suppression (subtracts red/pink channels).
    2. Ink segmentation (luminance thresholding).
    3. Centerline tracking across image columns with weighted centroid.
    4. Interpolation and smoothing.
    5. Normalization and linear resampling to 360 points.
    
    Returns:
        1D float32 numpy array of length target_length (360).
    """
    img = np.asarray(pil_img_rgb.convert("RGB"), dtype=np.float32) / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    gb = (g + b) * 0.5
    gray = gb
    red_mask = (r - gb) > 0.12  # Detect red/pink medical graph grid lines

    ink = gray < 0.85
    if ink.sum() < 100:
        raise ValueError("Insufficient ECG trace pixels detected in the image.")

    ys, xs = np.where(ink)
    y0, y1 = max(0, int(ys.min()) - 5), min(gray.shape[0] - 1, int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 5), min(gray.shape[1] - 1, int(xs.max()) + 5)
    crop = gray[y0 : y1 + 1, x0 : x1 + 1]

    h, w = crop.shape
    if w < 40 or h < 20:
        raise ValueError("Image crop is too small for waveform extraction.")

    # Select middle 70% vertical band to avoid header/footer text
    band_top = int(h * 0.15)
    band_bot = int(h * 0.90)
    band = crop[band_top:band_bot, :]
    band_red = red_mask[y0 : y1 + 1, x0 : x1 + 1][band_top:band_bot, :]
    bh = band.shape[0]

    # Weighted centerline per column
    darkness = (1.0 - band).clip(0.0, 1.0)
    darkness = darkness * (~band_red)
    weights = darkness * darkness

    y_idx = np.arange(bh, dtype=np.float32)[:, None]
    wsum = weights.sum(axis=0)
    weighted_y = (weights * y_idx).sum(axis=0) / np.maximum(wsum, 1e-6)
    col_min = band.argmin(axis=0).astype(np.float32)

    use_weighted = wsum > 0.05
    y_est = np.where(use_weighted, weighted_y.astype(np.float32), col_min)

    valid = (band.min(axis=0) < 0.8) | use_weighted
    if valid.sum() < max(10, w // 10):
        raise ValueError("Trace extraction failed (insufficient continuous trace).")

    x = np.arange(w, dtype=np.float32)
    y = np.full((w,), np.nan, dtype=np.float32)
    y[valid] = y_est[valid]

    # Interpolate missing columns
    if np.isnan(y).any():
        xp = x[~np.isnan(y)]
        fp = y[~np.isnan(y)]
        y = np.interp(x, xp, fp).astype(np.float32)

    # Smooth the extracted centerline (moving average)
    if w >= 9:
        k = 7
        pad = k // 2
        y_pad = np.pad(y, (pad, pad), mode="edge")
        kernel = np.ones((k,), dtype=np.float32) / float(k)
        y = np.convolve(y_pad, kernel, mode="valid").astype(np.float32)

    # Invert so peak deflection is positive
    sig = (bh - 1.0 - y).astype(np.float32)

    # Normalize amplitude
    sig = sig - float(np.median(sig))
    scale = float(np.std(sig))
    if scale > 1e-6:
        sig = sig / scale

    # Resample to target length (360)
    x_new = np.linspace(0.0, w - 1.0, target_length, dtype=np.float32)
    sig_resampled = np.interp(x_new, x, sig).astype(np.float32)
    return sig_resampled


def assess_signal_quality(signal: np.ndarray) -> Dict[str, object]:
    """Check ECG signal against baseline clinical acquisition criteria.
    
    Identifies flatlines, missing/infinite values, and clipping.
    """
    values = np.asarray(signal, dtype=np.float32).flatten()
    if values.size < 30:
        return {"usable": False, "reason": "Signal segment too short (<30 samples)."}
    if not np.all(np.isfinite(values)):
        return {"usable": False, "reason": "Signal contains NaN or infinite values."}

    ptp = float(np.ptp(values))
    if ptp < 1e-6:
        return {"usable": False, "reason": "Signal is flatline (no amplitude variation)."}

    lo, hi = float(values.min()), float(values.max())
    clipping_ratio = float(np.mean((values == lo) | (values == hi)))
    if clipping_ratio > 0.15:
        return {"usable": True, "warning": "High degree of signal clipping detected."}

    return {"usable": True, "amplitude_range": ptp, "clipping_ratio": clipping_ratio}
