"""Train a small neural network on the course's MNIST CSV files."""

import argparse

import numpy as np

from simple_nn_utseus import (
    Dense,
    ReLU,
    load_mnist_from_csv,
    predict,
    print_network_architecture,
    set_random_seed,
    train_network,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", nargs="?", default="mnist_train.csv")
    parser.add_argument("test_csv", nargs="?", default="mnist_test.csv")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    set_random_seed(42)
    data = load_mnist_from_csv(args.train_csv, args.test_csv, val_split=0.1)
    X_train, y_train, X_val, y_val, X_test, y_test = data
    print(f"Examples - train: {len(X_train)}, validation: {len(X_val)}, test: {len(X_test)}")

    network = [Dense(784, 128), ReLU(), Dense(128, 64), ReLU(), Dense(64, 10)]
    print_network_architecture(network)
    train_network(network, X_train, y_train, X_val, y_val, num_epochs=args.epochs)
    accuracy = np.mean(predict(network, X_test) == y_test)
    print(f"Test accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
