import numpy as np
import pytest

from simple_nn_utseus import (
    Dense,
    ReLU,
    forward,
    predict,
    set_random_seed,
    softmax,
    softmax_crossentropy_with_logits,
    train,
    train_network,
)


def test_forward_and_prediction_shapes():
    network = [Dense(4, 3), ReLU(), Dense(3, 2)]
    X = np.zeros((8, 4))
    assert [activation.shape for activation in forward(network, X)] == [(8, 3), (8, 3), (8, 2)]
    predictions = predict(network, X)
    assert predictions.shape == (8,)
    assert np.issubdtype(predictions.dtype, np.integer)
    assert set(predictions) <= {0, 1}


def test_training_reduces_loss():
    set_random_seed(42)
    X, y = np.eye(10), np.arange(10)
    network = [Dense(10, 10, learning_rate=0.2)]
    losses = [train(network, X, y) for _ in range(100)]
    assert losses[-1] < losses[0]
    np.testing.assert_array_equal(predict(network, X), y)


def test_train_network_reports_train_and_validation_metrics(capsys):
    network = [Dense(2, 2)]
    X, y = np.eye(2), np.arange(2)
    train_network(network, X, y, X, y, num_epochs=2)
    output = capsys.readouterr().out
    assert "Epoch 2/2" in output
    assert "Train Acc:" in output and "Val Acc:" in output


def test_softmax_probabilities_and_crossentropy_are_stable():
    logits = np.array([[1000.0, 999.0, 998.0], [0.0, -1000.0, -2000.0]])
    labels = np.array([0, 2])
    with np.errstate(over="raise"):
        probabilities = softmax(logits)
        loss, grad = softmax_crossentropy_with_logits(logits, labels)
    np.testing.assert_allclose(probabilities.sum(axis=1), [1, 1])
    expected_prob = np.exp([0., -1., -2.])
    expected_prob /= expected_prob.sum()
    np.testing.assert_allclose(probabilities[0], expected_prob)
    assert loss == pytest.approx((-np.log(expected_prob[0]) + 2000) / 2)
    expected_gradient = probabilities.copy()
    expected_gradient[[0, 1], labels] -= 1
    np.testing.assert_allclose(grad, expected_gradient / 2)


def test_crossentropy_rejects_invalid_label():
    with pytest.raises(ValueError, match="valid class indices"):
        softmax_crossentropy_with_logits(np.zeros((1, 2)), [2])
