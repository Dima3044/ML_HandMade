import numpy as np


class LogisticRegression:
    def __init__(self, eta=0.1, n_iter=50, random_state=42):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    def _count_loss(self, target, p):
        eps = 1e-5
        p = np.clip(p, eps, 1 - eps)
        return -np.mean(target * np.log(p) + (1 - target) * np.log(1 - p))

    def _count_grad(self, X, y, probas):
        dfdw = -X.T @ (y - probas) / y.shape[0]
        dfdb = -np.mean(y - probas)
        return dfdw, dfdb

    def _initialize_weights(self, size):
        rng = np.random.RandomState(self.random_state)
        self.w_ = rng.normal(loc=0.0, scale=0.01, size=size)
        self.b_ = 0.0

    def _grad_step(self, dfdw, dfdb):
        self.w_ -= self.eta * dfdw
        self.b_ -= self.eta * dfdb

    def sigmoid(self, z):
        z = np.clip(z, -250, 250)
        return 1 / (1 + np.exp(-z))

    def predict_proba(self, X):
        return self.sigmoid(X @ self.w_ + self.b_)

    def predict(self, X, threshold=0.5):
        probas = self.predict_proba(X)
        return np.where(probas > threshold, 1, 0)

    def fit(self, X, y, X_test=None, y_test=None):
        self._initialize_weights(X.shape[-1])
        self.losses_ = []
        if X_test is not None and y_test is not None:
            self.test_losses_ = []

        for _ in range(self.n_iter):
            probas = self.predict_proba(X)
            loss = self._count_loss(y, probas)
            self.losses_.append(loss)

            if X_test is not None and y_test is not None:
                y_test_probas = self.predict_proba(X_test)
                test_loss = self._count_loss(y_test, y_test_probas)
                self.test_losses_.append(test_loss)

            dfdw, dfdb = self._count_grad(X, y, probas)
            self._grad_step(dfdw, dfdb)
        return self