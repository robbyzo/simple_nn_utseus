"""Activation layers."""

import numpy as np

from .base import Layer


class ReLU(Layer):
    """Rectify negative inputs to zero."""

    def forward(self, input):
        self.input = np.asarray(input)
        return np.maximum(0, self.input)

    def backward(self, grad_output):
        return grad_output * (self.input > 0)


class Sigmoid(Layer):
    """Apply the logistic sigmoid with a stable exponential."""

    def forward(self, input):
        input = np.asarray(input, dtype=float)
        self.output = np.exp(-np.logaddexp(0, -input))
        return self.output

    def backward(self, grad_output):
        return grad_output * self.output * (1 - self.output)
