import numpy as np
import pandas as pd
import pytest

from simple_nn_utseus import load_mnist_from_csv


def test_loader_reads_both_header_formats_and_splits_reproducibly(tmp_path):
    train_csv, test_csv = tmp_path / "train.csv", tmp_path / "test.csv"
    labels = np.arange(10)
    images = np.broadcast_to((labels * 25)[:, None], (10, 784))
    frame = pd.DataFrame(np.column_stack([labels, images]))
    frame.columns = ["label"] + [f"pixel{n}" for n in range(784)]
    frame.to_csv(train_csv, index=False)
    frame.iloc[:3].to_csv(test_csv, index=False, header=False)

    arrays = load_mnist_from_csv(train_csv, test_csv, val_split=0.3)
    X_train, y_train, X_val, y_val, X_test, y_test = arrays
    assert X_train.shape == (7, 784)
    assert X_val.shape == (3, 784)
    assert X_test.shape == (3, 784)
    assert X_train.dtype == np.float32
    assert set(y_train).isdisjoint(y_val)
    assert set(y_train) | set(y_val) == set(labels)
    np.testing.assert_array_equal(y_test, [0, 1, 2])
    np.testing.assert_allclose(X_train[:, 0], y_train * 25 / 255, atol=1e-7)
    for first, second in zip(arrays, load_mnist_from_csv(train_csv, test_csv, val_split=0.3)):
        np.testing.assert_array_equal(first, second)


def test_loader_rejects_wrong_number_of_pixels(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("label,pixel0\n1,255\n", encoding="utf-8")
    with pytest.raises(ValueError, match="784 pixel columns"):
        load_mnist_from_csv(path, path)
