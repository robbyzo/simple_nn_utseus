"""Internal weight initialization."""

import numpy as np


def _he_initialization(input_size, output_size):
    return np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
