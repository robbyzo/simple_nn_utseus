"""Fully connected layer with gradient descent updates."""

import numpy as np

from ._utils import _he_initialization
from .base import Layer


class Dense(Layer):
    """Map each row to input @ weights + biases."""

    def __init__(self, input_units, output_units, learning_rate=0.1):
        self.learning_rate = learning_rate
        self.weights = _he_initialization(input_units, output_units)
        self.biases = np.zeros(output_units)

    def forward(self, input):
        self.input = np.asarray(input)
        return self.input @ self.weights + self.biases

    def backward(self, grad_output):
        grad_weights = self.input.T @ grad_output
        grad_biases = grad_output.sum(axis=0)
        grad_input = grad_output @ self.weights.T
        self.weights -= self.learning_rate * grad_weights
        self.biases -= self.learning_rate * grad_biases
        return grad_input
