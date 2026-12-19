"""Glue code: prepares data, runs an algorithm, returns (matplotlib Figure, report text).
Used by both the GUI and the command-line mode."""
import os
import numpy as np
from matplotlib.figure import Figure

from .utils import (one_hot, train_test_split, terciles,
                    classification_report)
from .decision_tree import DecisionTree
from .knn import KNN

TARGETS = ["Price tier", "Sales level"]
CLASS_LABELS = {"Price tier": ["Low", "Medium", "High"],
                "Sales level": ["Slow", "Average", "Best-seller"]}


def prepare(data, target="Price tier"):
    """Build X / y and the same train-test split for both algorithms."""
    labels = CLASS_LABELS[target]
    if target == "Price tier":
        y, q1, q2 = terciles(data["price"], labels)
        num = ["cost", "discount_pct", "rating", "quantity_sold", "stock"]
        note = (f"Target: Price tier (EGP)  {labels[0]} <= {q1:.0f} < {labels[1]} "
                f"<= {q2:.0f} < {labels[2]}")
    else:
        y, q1, q2 = terciles(data["quantity_sold"], labels)
        num = ["price", "discount_pct", "rating", "stock"]
        note = (f"Target: Sales level (units)  {labels[0]} <= {q1:.0f} < {labels[1]} "
                f"<= {q2:.0f} < {labels[2]}")
    cat, cat_names = one_hot(data["category"])
    brd, brd_names = one_hot(data["brand"])
    X = np.hstack([np.column_stack([data[n] for n in num]), cat, brd])
    names = num + [f"cat_{c}" for c in cat_names] + [f"brand_{b}" for b in brd_names]
    Xtr, Xte, ytr, yte = train_test_split(X, y)
    return dict(Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, names=names,
                labels=labels, note=note, target=target)


def _plot_cm(ax, cm, labels, title):
    ax.imshow(cm, cmap="Blues")
    n = len(labels)
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")


def _tree(P, depth):
    t = DecisionTree(max_depth=depth).fit(P["Xtr"], P["ytr"], P["names"])
    return t, classification_report(P["yte"], t.predict(P["Xte"]), P["labels"])


def _knn(P, k):
    m = KNN(k=k).fit(P["Xtr"], P["ytr"])
    return m, classification_report(P["yte"], m.predict(P["Xte"]), P["labels"])


def run_tree(data, target="Price tier", max_depth=4):
    P = prepare(data, target)
    tree, rep = _tree(P, max_depth)
    fig = Figure(figsize=(10, 4.6))
    ax1, ax2 = fig.add_subplot(121), fig.add_subplot(122)
    top = np.argsort(tree.importances_)[::-1][:8][::-1]
    ax1.barh([P["names"][i] for i in top], tree.importances_[top], color="#2ca02c")
    ax1.set_title("Top features (importance)")
    _plot_cm(ax2, rep["cm"], P["labels"], f"Confusion matrix - acc {rep['accuracy']:.1%}")
    fig.tight_layout()
    text = (f"Decision Tree (max depth = {max_depth})\n{P['note']}\n\n"
            f"Accuracy (test) = {rep['accuracy']:.2%}   Macro F1 = {rep['macro_f1']:.3f}\n\n"
            f"{rep['text']}\n\nTree rules:\n{tree.to_text()}")
    return fig, text


def run_knn(data, target="Price tier", k=5):
    P = prepare(data, target)
    _, rep = _knn(P, k)
    fig = Figure(figsize=(10, 4.6))
    ax1, ax2 = fig.add_subplot(121), fig.add_subplot(122)
    x = np.arange(len(P["labels"])); w = 0.27
    for off, idx, name in [(-w, 1, "Precision"), (0, 2, "Recall"), (w, 3, "F1")]:
        ax1.bar(x + off, [r[idx] for r in rep["rows"]], w, label=name)
    ax1.set_xticks(x); ax1.set_xticklabels(P["labels"]); ax1.set_ylim(0, 1.05)
    ax1.set_title("Per-class metrics"); ax1.legend()
    _plot_cm(ax2, rep["cm"], P["labels"], f"Confusion matrix - acc {rep['accuracy']:.1%}")
    fig.tight_layout()
    text = (f"KNN (k = {k}, Euclidean distance, standardized features)\n{P['note']}\n\n"
            f"Accuracy (test) = {rep['accuracy']:.2%}   Macro F1 = {rep['macro_f1']:.3f}\n\n"
            f"{rep['text']}")
    return fig, text


def run_best_k(data, target="Price tier", kmax=25):
    """Pick k using a validation split taken from the TRAINING data (no test leakage)."""
    P = prepare(data, target)
    Xa, Xv, ya, yv = train_test_split(P["Xtr"], P["ytr"], test_size=0.2, seed=1)
    ks = list(range(1, kmax + 1))
    accs = [float((KNN(k=k).fit(Xa, ya).predict(Xv) == yv).mean()) for k in ks]
    best = ks[int(np.argmax(accs))]
    _, rep = _knn(P, best)
    fig = Figure(figsize=(7, 4.6))
    ax = fig.add_subplot(111)
    ax.plot(ks, accs, "o-")
    ax.axvline(best, color="r", ls="--", label=f"best k = {best}")
    ax.set_xlabel("k"); ax.set_ylabel("Validation accuracy")
    ax.set_title("KNN: choosing k"); ax.legend()
    text = ("KNN - best k search (validation split of training data)\n" + P["note"] + "\n\n"
            + "\n".join(f"k={k:<3d} val acc = {a:.3f}" for k, a in zip(ks, accs))
            + f"\n\nBest k = {best}\nTest accuracy with k={best}: {rep['accuracy']:.2%}")
    return fig, text


def run_compare(data, target="Price tier", max_depth=4, k=5):
    P = prepare(data, target)
    tree, rt = _tree(P, max_depth)
    _, rk = _knn(P, k)
    fig = Figure(figsize=(13, 4.4))
    a1, a2, a3 = fig.add_subplot(131), fig.add_subplot(132), fig.add_subplot(133)
    names = ["Decision Tree", "KNN"]
    x = np.arange(2); w = 0.35
    a1.bar(x - w / 2, [rt["accuracy"], rk["accuracy"]], w, label="Accuracy")
    a1.bar(x + w / 2, [rt["macro_f1"], rk["macro_f1"]], w, label="Macro F1")
    a1.set_xticks(x); a1.set_xticklabels(names); a1.set_ylim(0, 1.05)
    a1.set_title("Comparison"); a1.legend(loc="lower right")
    _plot_cm(a2, rt["cm"], P["labels"], "Decision Tree")
    _plot_cm(a3, rk["cm"], P["labels"], "KNN")
    fig.tight_layout()
    winner = "Decision Tree" if rt["accuracy"] >= rk["accuracy"] else "KNN"
    text = (f"Comparison on the same test set\n{P['note']}\n\n"
            f"Decision Tree (depth={max_depth}): acc {rt['accuracy']:.2%}, F1 {rt['macro_f1']:.3f}\n"
            f"KNN (k={k}):                acc {rk['accuracy']:.2%}, F1 {rk['macro_f1']:.3f}\n\n"
            f"Higher accuracy: {winner}\n\n--- Decision Tree ---\n{rt['text']}\n\n--- KNN ---\n{rk['text']}")
    return fig, text


def save_result(name, fig, text, folder):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, f"{name}.png"), dpi=120)
    with open(os.path.join(folder, f"{name}.txt"), "w", encoding="utf-8") as f:
        f.write(text)
