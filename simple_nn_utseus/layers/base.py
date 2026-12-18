"""Base interface for a neural-network layer."""


class Layer:
    """Pass values and gradients through unchanged."""

    def forward(self, input):
        return input

    def backward(self, grad_output):
        return grad_output
