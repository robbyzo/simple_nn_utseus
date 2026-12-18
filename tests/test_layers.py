import numpy as np

from simple_nn_utseus import Dense, Layer, ReLU, Sigmoid


def test_base_layer_passes_through_inputs_and_gradients():
    values = np.array([[1.0, 2.0, 3.0]])
    layer = Layer()
    np.testing.assert_array_equal(layer.forward(values), values)
    np.testing.assert_array_equal(layer.backward(values), values)


def test_dense_initialization_and_batch_shape():
    layer = Dense(10, 5, learning_rate=0.01)
    assert layer.weights.shape == (10, 5)
    assert layer.biases.shape == (5,)
    assert layer.learning_rate == 0.01
    assert layer.forward(np.zeros((32, 10))).shape == (32, 5)


def test_dense_uses_original_weights_for_input_gradient_and_updates_parameters():
    layer = Dense(2, 1, learning_rate=0.1)
    layer.weights[:] = [[2], [-1]]
    X = np.array([[1, 2], [3, 4]])
    np.testing.assert_allclose(layer.forward(X), [[0], [2]])
    upstream = np.array([[1], [2]])
    np.testing.assert_allclose(layer.backward(upstream), [[2, -1], [4, -2]])
    np.testing.assert_allclose(layer.weights, [[1.3], [-2]])
    np.testing.assert_allclose(layer.biases, [-0.3])


def test_relu_forward_and_backward_include_zero():
    layer = ReLU()
    x = np.array([[-1, 0, 2, -3, 4]])
    np.testing.assert_array_equal(layer.forward(x), [[0, 0, 2, 0, 4]])
    np.testing.assert_array_equal(layer.backward(np.ones_like(x)), [[0, 0, 1, 0, 1]])


def test_sigmoid_handles_extreme_inputs():
    layer = Sigmoid()
    x = np.array([[-1000.0, 0.0, 1000.0]])
    with np.errstate(over="raise"):
        np.testing.assert_allclose(layer.forward(x), [[0, 0.5, 1]])
    np.testing.assert_allclose(layer.backward(np.ones_like(x)), [[0, 0.25, 0]])
