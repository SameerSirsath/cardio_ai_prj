"""
Inference & Risk Assessment Engine
Course: Advanced Neural Network Architectures (2307411T)

Handles:
- Batch and single-sample prediction.
- Top-K probability extraction.
- Clinical risk tier assignment (Normal vs Arrhythmia Risk).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

from .preprocessing import prepare_signal_input


def predict_sample(
    model: tf.keras.Model,
    signal: Union[np.ndarray, List[float]],
    labels: Optional[Dict[int, str]] = None,
    top_k: int = 3,
) -> Dict[str, object]:
    """Execute forward inference for a single ECG signal segment.
    
    Returns:
        dict containing:
        - 'predicted_class': str
        - 'confidence': float (0.0 to 1.0)
        - 'risk_level': str ('LOW RISK' or 'HIGH RISK')
        - 'status': str (badge summary)
        - 'top_k': list of tuples [(class_name, probability), ...]
        - 'all_probabilities': list of float
    """
    if labels is None:
        labels = {
            0: "Normal",
            1: "PVC",
            2: "Atrial_Premature",
            3: "LBBB",
            4: "RBBB",
            5: "Other",
        }

    # Format input to (1, 360, 1)
    x = prepare_signal_input(signal)

    # Forward pass
    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    conf = float(probs[pred_idx])
    pred_label = labels.get(pred_idx, f"Class_{pred_idx}")

    # Top-K ranking
    sorted_indices = np.argsort(probs)[::-1][:top_k]
    top_k_list = [
        (labels.get(int(idx), f"Class_{idx}"), float(probs[idx]))
        for idx in sorted_indices
    ]

    # Clinical Risk Rule
    is_normal = pred_label.strip().lower() == "normal"
    if is_normal and conf >= 0.60:
        risk_level = "LOW RISK"
        status = "✅ Normal Cardiac Rhythm"
        recommendation = "ECG morphology is within normal parameters. Continue regular monitoring."
    else:
        risk_level = "HIGH RISK"
        status = f"🚨 Arrhythmia Detected: {pred_label}"
        recommendation = "Abnormal cardiac deflection pattern detected. Immediate clinical review recommended."

    return {
        "predicted_class": pred_label,
        "predicted_index": pred_idx,
        "confidence": conf,
        "risk_level": risk_level,
        "status": status,
        "recommendation": recommendation,
        "top_k": top_k_list,
        "all_probabilities": [float(p) for p in probs],
        "prepared_waveform": x[0, :, 0],
    }
