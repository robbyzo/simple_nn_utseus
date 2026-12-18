"""Utilities for repeatable examples and readable model summaries."""

import numpy as np


def set_random_seed(seed=42):
    """Seed NumPy's random number generator."""
    np.random.seed(seed)


def print_network_architecture(network):
    """Print the layer types and dense input and output sizes."""
    print("Network architecture")
    for idx, layer in enumerate(network, 1):
        width = ""
        if hasattr(layer, "weights"):
            input_size, output_size = layer.weights.shape
            width = f" ({input_size} -> {output_size})"
        print(f"  {idx}. {type(layer).__name__}{width}")
