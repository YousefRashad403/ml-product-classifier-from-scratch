"""Helper functions shared by the algorithms (numpy only)."""
import csv
import numpy as np

NUMERIC = ["cost", "price", "discount_pct", "quantity_sold", "rating", "stock"]


def load_dataset(path):
    """Read the CSV into a dict: column name -> numpy array (numbers) or list (text)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    data = {}
    for col in rows[0].keys():
        values = [r[col] for r in rows]
        data[col] = np.array(values, dtype=float) if col in NUMERIC else values
    return data


def standardize(X, mean=None, std=None):
    """Z-score scaling. Returns (X_scaled, mean, std)."""
    if mean is None:
        mean, std = X.mean(axis=0), X.std(axis=0)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std


def one_hot(values, categories=None):
    categories = categories or sorted(set(values))
    M = np.zeros((len(values), len(categories)))
    for i, v in enumerate(values):
        M[i, categories.index(v)] = 1
    return M, categories


def train_test_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = int(len(X) * (1 - test_size))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], X[te], y[tr], y[te]


def terciles(values, labels):
    """Split a numeric column into 3 equal-sized groups named by `labels`."""
    q1, q2 = np.quantile(values, [1 / 3, 2 / 3])
    y = np.where(values <= q1, labels[0], np.where(values <= q2, labels[1], labels[2]))
    return y, q1, q2


def confusion_matrix(y_true, y_pred, labels):
    return np.array([[int(((y_true == a) & (y_pred == b)).sum()) for b in labels] for a in labels])


def classification_report(y_true, y_pred, labels):
    """Accuracy + per-class precision / recall / F1 + macro F1, and a printable table."""
    cm = confusion_matrix(y_true, y_pred, labels)
    rows, f1s = [], []
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        p = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        r = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        rows.append((lab, p, r, f1, int(cm[i, :].sum())))
        f1s.append(f1)
    acc = float((y_true == y_pred).mean())
    lines = [f"{'Class':<12}{'Precision':>10}{'Recall':>9}{'F1':>7}{'Support':>9}"]
    lines += [f"{l:<12}{p:>10.2f}{r:>9.2f}{f:>7.2f}{s:>9d}" for l, p, r, f, s in rows]
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)), "cm": cm,
            "rows": rows, "text": "\n".join(lines)}
