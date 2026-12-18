"""Load normalized MNIST images from CSV files."""

import csv

import numpy as np
import pandas as pd

from ._preprocessing import _create_validation_split, _normalize_images


def _read_mnist(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        first_row = next(csv.reader(stream), [])
        header = 0 if first_row and first_row[0].strip().lower() == "label" else None
        stream.seek(0)
        data = pd.read_csv(stream, header=header, dtype=np.float32).to_numpy()

    if not len(data) or data.shape[1] != 785:
        raise ValueError(f"{path} must contain labels and 784 pixel columns")
    labels, images = data[:, 0], data[:, 1:]
    if not np.isin(labels, np.arange(10)).all():
        raise ValueError(f"{path} contains labels outside the digits 0 to 9")
    if not np.all((0 <= images) & (images <= 255)):
        raise ValueError(f"{path} contains pixels outside the range 0 to 255")
    return _normalize_images(images), labels.astype(np.int64)


def load_mnist_from_csv(train_csv_path, test_csv_path, val_split=0.1):
    """Return X and y for the train, validation, and test splits, in that order.

    CSV files can use a label header or start with the first example.
    Each row contains one digit label and 784 grayscale pixel values.
    """
    if not 0 <= val_split < 1:
        raise ValueError("val_split must be at least 0 and below 1")
    X, y = _read_mnist(train_csv_path)
    X_test, y_test = _read_mnist(test_csv_path)
    X_train, y_train, X_val, y_val = _create_validation_split(X, y, val_split)
    return X_train, y_train, X_val, y_val, X_test, y_test
