"""
Neural Network Architectures for Arrhythmia Classification
Course: Advanced Neural Network Architectures (2307411T)

Defines:
1. 1D Convolutional Neural Network (CNN) for raw ECG signals.
2. Dual-Branch Multimodal Fusion Network (Signal 1D-CNN + Image 2D-CNN).
3. Model loading and label management utilities.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

try:
    import keras
    from keras import layers, models
except ImportError:
    import tensorflow as tf
    from tensorflow.keras import layers, models


def build_1d_cnn(
    input_shape: Tuple[int, int] = (360, 1), 
    num_classes: int = 6
) -> tf.keras.Model:
    """Constructs a Deep 1D Convolutional Neural Network for ECG signal classification.
    
    Architecture:
    - Block 1: Conv1D (64 filters, kernel 5) -> BatchNorm -> ReLU -> MaxPool1D -> Dropout(0.2)
    - Block 2: Conv1D (128 filters, kernel 5) -> BatchNorm -> ReLU -> MaxPool1D -> Dropout(0.2)
    - Block 3: Conv1D (256 filters, kernel 3) -> BatchNorm -> ReLU -> GlobalAvgPool1D -> Dropout(0.3)
    - Dense Classifier: Dense(256, ReLU) -> Dropout(0.4) -> Dense(num_classes, Softmax)
    """
    inputs = layers.Input(shape=input_shape, name="ecg_signal_input")

    # Convolutional Block 1
    x = layers.Conv1D(64, kernel_size=5, padding="same", name="conv1d_block1")(inputs)
    x = layers.BatchNormalization(name="bn_block1")(x)
    x = layers.Activation("relu", name="relu_block1")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_block1")(x)
    x = layers.Dropout(0.2, name="dropout_block1")(x)

    # Convolutional Block 2
    x = layers.Conv1D(128, kernel_size=5, padding="same", name="conv1d_block2")(x)
    x = layers.BatchNormalization(name="bn_block2")(x)
    x = layers.Activation("relu", name="relu_block2")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_block2")(x)
    x = layers.Dropout(0.2, name="dropout_block2")(x)

    # Convolutional Block 3
    x = layers.Conv1D(256, kernel_size=3, padding="same", name="conv1d_block3")(x)
    x = layers.BatchNormalization(name="bn_block3")(x)
    x = layers.Activation("relu", name="relu_block3")(x)
    x = layers.GlobalAveragePooling1D(name="global_avgpool")(x)
    x = layers.Dropout(0.3, name="dropout_block3")(x)

    # Fully Connected Dense Head
    x = layers.Dense(256, activation="relu", name="dense_fc1")(x)
    x = layers.Dropout(0.4, name="dropout_fc1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classification_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="CardioAI_1D_CNN")
    return model


def build_multimodal_model(
    signal_shape: Tuple[int, int] = (360, 1),
    image_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 9,
) -> tf.keras.Model:
    """Builds a dual-branch Multimodal Fusion architecture for concurrent signal & image analysis."""
    # Branch 1: 1D Signal ConvNet
    signal_in = layers.Input(shape=signal_shape, name="multimodal_signal_in")
    sx = layers.Conv1D(32, 3, activation="relu")(signal_in)
    sx = layers.Conv1D(64, 3, activation="relu")(sx)
    sx = layers.GlobalMaxPooling1D()(sx)
    sx = layers.Dense(128, activation="relu")(sx)
    sx = layers.Dropout(0.4)(sx)

    # Branch 2: 2D Image ConvNet
    image_in = layers.Input(shape=image_shape, name="multimodal_image_in")
    ix = layers.Conv2D(32, (3, 3), activation="relu")(image_in)
    ix = layers.MaxPooling2D((2, 2))(ix)
    ix = layers.Conv2D(64, (3, 3), activation="relu")(ix)
    ix = layers.MaxPooling2D((2, 2))(ix)
    ix = layers.Conv2D(128, (3, 3), activation="relu")(ix)
    ix = layers.GlobalAveragePooling2D()(ix)
    ix = layers.Dense(128, activation="relu")(ix)
    ix = layers.Dropout(0.4)(ix)

    # Feature Fusion & Classification Head
    combined = layers.concatenate([sx, ix], name="feature_fusion")
    cx = layers.Dense(256, activation="relu")(combined)
    cx = layers.Dropout(0.5)(cx)
    cx = layers.Dense(128, activation="relu")(cx)
    output = layers.Dense(num_classes, activation="softmax", name="multimodal_output")(cx)

    model = models.Model(inputs=[signal_in, image_in], outputs=output, name="CardioAI_Multimodal_CNN")
    return model


def load_model(model_path: Union[str, Path]):
    """Load pre-trained Keras model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    try:
        import keras
        return keras.models.load_model(str(path))
    except Exception:
        import tensorflow as tf
        return tf.keras.models.load_model(str(path))


def load_labels(labels_path: Optional[Union[str, Path]] = None) -> Dict[int, str]:
    """Load JSON label map, defaulting to standard 6-class MIT-BIH taxonomy."""
    default_classes = {
        0: "Normal",
        1: "PVC",
        2: "Atrial_Premature",
        3: "LBBB",
        4: "RBBB",
        5: "Other",
    }
    if labels_path is None:
        return default_classes

    path = Path(labels_path)
    if not path.exists():
        return default_classes

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Parse dict of int -> name or name -> int
        if isinstance(data, dict):
            # Check if keys are integers as strings
            if all(k.isdigit() for k in data.keys()):
                return {int(k): str(v) for k, v in data.items()}
            # Otherwise name -> index
            return {int(v): str(k) for k, v in data.items()}
        elif isinstance(data, list):
            return {i: str(name) for i, name in enumerate(data)}
        return default_classes
    except Exception:
        return default_classes
