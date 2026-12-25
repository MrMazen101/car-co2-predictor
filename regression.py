"""Linear regression trained with gradient descent, written with NumPy only."""
import numpy as np


class LinearRegressionGD:
    """Finds the weights step by step by moving against the slope of the error.

    The features are scaled first. Without that, columns with large values make the steps overshoot.
    """

    def __init__(self, learning_rate=0.1, iterations=2000):
        self.learning_rate = learning_rate
        self.iterations = iterations

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.mean_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0  # a constant column carries no information
        scaled = (X - self.mean_) / self.scale_

        weights, bias = np.zeros(X.shape[1]), 0.0
        self.cost_history_ = []
        for _ in range(self.iterations):
            error = scaled @ weights + bias - y
            weights -= self.learning_rate * scaled.T @ error / len(y)
            bias -= self.learning_rate * error.mean()
            self.cost_history_.append(float((error ** 2).mean()))

        # Convert back, so the weights apply to the original units.
        self.coef_ = weights / self.scale_
        self.intercept_ = float(bias - self.coef_ @ self.mean_)
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
