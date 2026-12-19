"""Decision tree classifier from scratch (Gini impurity, binary splits)."""
import numpy as np


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None, n=0):
        self.feature, self.threshold = feature, threshold
        self.left, self.right = left, right
        self.value, self.n = value, n      # value = predicted class index (leaves)


class DecisionTree:
    def __init__(self, max_depth=4, min_samples_split=10):
        self.max_depth, self.min_samples_split = max_depth, min_samples_split
        self.root = None

    # ---- training ----
    def fit(self, X, y, feature_names=None):
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.feature_names = feature_names or [f"x{i}" for i in range(X.shape[1])]
        self.importances_ = np.zeros(X.shape[1])
        self.root = self._grow(X, y_idx, 0)
        s = self.importances_.sum()
        self.importances_ = self.importances_ / s if s else self.importances_
        return self

    def _best_split(self, X, y):
        n, k = len(y), len(self.classes_)
        best = (None, None, np.inf)        # feature, threshold, weighted gini
        for f in range(X.shape[1]):
            order = np.argsort(X[:, f])
            xs, ys = X[order, f], y[order]
            onehot = np.eye(k)[ys]
            left = np.cumsum(onehot, axis=0)[:-1]
            right = onehot.sum(0) - left
            nl = np.arange(1, n)
            nr = n - nl
            g_l = 1 - ((left / nl[:, None]) ** 2).sum(1)
            g_r = 1 - ((right / nr[:, None]) ** 2).sum(1)
            w = (nl * g_l + nr * g_r) / n
            w[xs[1:] == xs[:-1]] = np.inf   # cannot split between equal values
            i = int(w.argmin())
            if w[i] < best[2]:
                best = (f, (xs[i] + xs[i + 1]) / 2, w[i])
        return best

    @staticmethod
    def _gini(y, k):
        p = np.bincount(y, minlength=k) / len(y)
        return 1 - (p ** 2).sum()

    def _grow(self, X, y, depth):
        k = len(self.classes_)
        majority = int(np.bincount(y, minlength=k).argmax())
        node = Node(value=majority, n=len(y))
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            return node
        f, t, w = self._best_split(X, y)
        parent = self._gini(y, k)
        if f is None or w >= parent:
            return node
        self.importances_[f] += (parent - w) * len(y)
        mask = X[:, f] <= t
        node.feature, node.threshold = f, t
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    # ---- prediction ----
    def _predict_one(self, x):
        node = self.root
        while node.feature is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X):
        return self.classes_[[self._predict_one(x) for x in X]]

    # ---- display ----
    def to_text(self):
        lines = []

        def walk(node, indent):
            pad = "|   " * indent
            if node.feature is None:
                lines.append(f"{pad}-> {self.classes_[node.value]}  (n={node.n})")
                return
            name = self.feature_names[node.feature]
            lines.append(f"{pad}if {name} <= {node.threshold:.2f}:")
            walk(node.left, indent + 1)
            lines.append(f"{pad}else:  # {name} > {node.threshold:.2f}")
            walk(node.right, indent + 1)

        walk(self.root, 0)
        return "\n".join(lines)
