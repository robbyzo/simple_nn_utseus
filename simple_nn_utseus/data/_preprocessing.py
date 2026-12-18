"""Internal MNIST preprocessing."""

import numpy as np


def _normalize_images(images):
    return images / np.float32(255)


def _create_validation_split(X, y, val_split=0.1, seed=42):
    rng = np.random.RandomState(seed)
    validation = rng.choice(len(X), int(len(X) * val_split), replace=False)
    training = np.ones(len(X), dtype=bool)
    training[validation] = False
    return X[training], y[training], X[validation], y[validation]
