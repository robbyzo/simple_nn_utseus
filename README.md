# Simple NN UTSEUS

Session 6 · Python Packaging · Yiwei Zou

This project packages the course's NumPy neural network for MNIST digit
classification. The top-level `simple_nn_utseus` namespace exposes the
classes and functions used by the example.

| Module | Responsibility |
| --- | --- |
| `data` | Read MNIST CSV files, divide pixels by 255, and create a reproducible validation split |
| `layers` | Compute Dense, ReLU, and Sigmoid forward and backward passes |
| `losses` | Compute softmax, mean cross-entropy, and the gradient for the output logits |
| `training` | Run forward propagation, backpropagation, parameter updates, and prediction |
| `utils` | Set NumPy's seed and print the model structure |

The example applies `Dense(784, 128) → ReLU → Dense(128, 64) → ReLU → Dense(64, 10)`.
Each image contributes 784 pixel values and each output score corresponds to one
digit. A training step calculates the loss and sends gradients backward through
the layers. The Dense layers use gradient descent to update their parameters.
The `__init__.py` files expose the public API. Modules with an underscore prefix
are implementation details.

## Install, test, and build

Run from this directory in a Python virtual environment.

    python -m pip install -e ".[dev]"
    python examples/verify_installation.py
    python -m pytest -q
    python -m build
    python -m twine check --strict dist/*

`pyproject.toml` declares the build backend, install-time dependencies, and
metadata. The build produces a wheel for installation and a source archive
from which the wheel can be rebuilt.

To install the built package in a separate environment, use the wheel path.

    python -m pip install dist/simple_nn_utseus-0.1.0-py3-none-any.whl

## Run the MNIST example

Place the two CSV files from the [course data directory](https://gitee.com/lundechen/data_engineering_master_2026_fall/tree/master/session-6/practice-1-with-python-packaging)
in this directory, or pass their paths as arguments. The data files are separate
from the Python distributions.

    python examples/train_mnist_example.py mnist_train.csv mnist_test.csv --epochs 50

The script takes a fixed validation split from the training CSV, prints the
training and validation accuracy per epoch, and evaluates on the supplied test CSV.

[Course instructions](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-6/practice-1-python-packaging.md)
