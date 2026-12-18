"""Forward propagation, backpropagation, and a full-batch training loop."""

import numpy as np

from ..losses import softmax_crossentropy_with_logits
from ._metrics import _compute_accuracy


def forward(network, X):
    """Return the output of each layer in order."""
    activations = []
    for layer in network:
        X = layer.forward(X)
        activations.append(X)
    return activations


def predict(network, X):
    """Predict each example's class from its largest logit."""
    return np.argmax(forward(network, X)[-1], axis=1)


def train(network, X, y):
    """Run one gradient descent step and return the batch's loss."""
    logits = forward(network, X)[-1]
    loss, gradient = softmax_crossentropy_with_logits(logits, y)
    for layer in reversed(network):
        gradient = layer.backward(gradient)
    return loss


def train_network(network, X_train, y_train, X_val, y_val, num_epochs=200):
    """Train on the full batch once per epoch and print accuracy metrics."""
    for epoch in range(num_epochs):
        loss = train(network, X_train, y_train)
        train_acc = _compute_accuracy(predict(network, X_train), y_train)
        val_acc = "n/a"
        if len(X_val):
            val_acc = f"{_compute_accuracy(predict(network, X_val), y_val):.4f}"
        print(
            f"Epoch {epoch + 1}/{num_epochs} - Loss: {loss:.4f}, "
            f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc}"
        )
