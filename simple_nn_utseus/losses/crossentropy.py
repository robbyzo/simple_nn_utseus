"""Stable softmax and mean cross-entropy for class-index labels."""

import numpy as np


def _softmax_terms(logits):
    logits = np.asarray(logits)
    if logits.ndim != 2 or not logits.shape[1]:
        raise ValueError("logits must have shape (batch_size, num_classes)")
    if not np.issubdtype(logits.dtype, np.floating):
        logits = logits.astype(float)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return shifted, exps, exps.sum(axis=1, keepdims=True)


def softmax(logits):
    """Return a probability distribution for each row of logits."""
    _, exps, totals = _softmax_terms(logits)
    return exps / totals


def softmax_crossentropy_with_logits(logits, labels):
    """Return mean loss and its gradient with respect to the logits."""
    shifted, exps, totals = _softmax_terms(logits)
    labels = np.asarray(labels)
    batch_size, num_classes = shifted.shape
    if not batch_size or labels.shape != (batch_size,):
        raise ValueError("Provide one integer label per example in a nonempty batch")
    if not np.issubdtype(labels.dtype, np.integer) or not np.all(
        (0 <= labels) & (labels < num_classes)
    ):
        raise ValueError("Labels must be valid class indices")

    rows = np.arange(batch_size)
    loss = np.mean(np.log(totals[:, 0]) - shifted[rows, labels])
    grad = exps / totals
    grad[rows, labels] -= 1
    return float(loss), grad / batch_size
