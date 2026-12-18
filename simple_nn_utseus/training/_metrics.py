"""Internal classification metrics."""

import numpy as np


def _compute_accuracy(predictions, labels):
    return np.mean(predictions == labels)
