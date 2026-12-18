"""Verify the installed package metadata and common public imports."""

from importlib.metadata import version

import numpy as np

import simple_nn_utseus as nn
from simple_nn_utseus.data import load_mnist_from_csv
from simple_nn_utseus.layers import Dense, ReLU


def main():
    assert version("simple_nn_utseus") == nn.__version__
    assert nn.load_mnist_from_csv is load_mnist_from_csv
    assert nn.Dense is Dense and nn.ReLU is ReLU
    network = [Dense(2, 4), ReLU(), Dense(4, 2)]
    predictions = nn.predict(network, np.asarray([[0.0, 1.0]]))
    assert predictions.shape == (1,)
    print(f"simple_nn_utseus {nn.__version__} imports and runs successfully.")
    print(nn.__file__)


if __name__ == "__main__":
    main()
