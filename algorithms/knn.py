"""K-Nearest Neighbors classifier from scratch (Euclidean distance, majority vote)."""
import numpy as np
from .utils import standardize


class KNN:
    def __init__(self, k=5, chunk=500):
        self.k = k
        self.chunk = chunk      # predict in chunks so large datasets don't blow up memory

    def fit(self, X, y):
        # KNN is distance based -> features must be on the same scale
        self.X, self.mean, self.std = standardize(X)
        self.classes_, self.y = np.unique(y, return_inverse=True)
        return self

    def _predict_chunk(self, Xs):
        k, C = min(self.k, len(self.X)), len(self.classes_)
        # squared Euclidean distances: ||a||^2 - 2ab + ||b||^2
        D = (Xs ** 2).sum(1)[:, None] - 2 * Xs @ self.X.T + (self.X ** 2).sum(1)[None, :]
        nn = np.argpartition(D, k - 1, axis=1)[:, :k]            # indices of k nearest
        lab = self.y[nn]                                          # their classes
        hit = lab[:, :, None] == np.arange(C)                     # (m, k, C) booleans
        votes = hit.sum(1)
        # tie-break: the class whose neighbours are closer wins
        w = 1.0 / (1.0 + np.sqrt(np.maximum(np.take_along_axis(D, nn, 1), 0)))
        score = votes + 1e-3 * (hit * w[:, :, None]).sum(1)
        return score.argmax(1)

    def predict(self, X):
        Xs, _, _ = standardize(X, self.mean, self.std)
        out = [self._predict_chunk(Xs[i:i + self.chunk]) for i in range(0, len(Xs), self.chunk)]
        return self.classes_[np.concatenate(out)]
