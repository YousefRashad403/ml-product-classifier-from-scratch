# Decision tree and KNN, from scratch

Two classifiers written by hand in numpy, and a small desktop app that trains them on a sports-clothing product catalogue, scores them and puts the two side by side.

No scikit-learn, no pandas, no ML library of any kind. The split search, the impurity maths, the distance computation, the vote, the metrics and the plots are all in this repo. That is the point of the project.

The written report is in **[docs/ml-from-scratch.pdf](docs/ml-from-scratch.pdf)**.

## What it predicts

Two three-class targets, each built by cutting a numeric column into terciles:

| Target | Classes | Built from |
| --- | --- | --- |
| Price tier | Low / Medium / High | `price` (EGP) |
| Sales level | Slow / Average / Best-seller | `quantity_sold` |

## Results

Both models, same 80/20 split (seed 42), measured on the held-out test set:

| Target | Decision tree (depth 4) | KNN (k = 5) |
| --- | --- | --- |
| Price tier | 96.50% accuracy, macro F1 0.965 | 86.75%, 0.866 |
| Sales level | 66.25%, 0.657 | 62.50%, 0.620 |

The price result is high for an honest reason: cost and price move together in this catalogue (correlation 0.968), so the tree can find the tier from cost and a few side signals. Sales level is the harder question, and 66% is the number worth looking at.

## The two algorithms

**Decision tree** (`algorithms/decision_tree.py`) — CART-style binary tree on Gini impurity, `max_depth=4`, `min_samples_split=10`. Every candidate split for a feature is scored in one vectorized pass: sort the column, cumulate one-hot class counts left to right, and evaluate all thresholds at once. It refuses to split between equal values, stops when a split does not beat the parent's impurity, records feature importance as impurity decrease weighted by sample count, and can print itself as an if/else rule dump.

**KNN** (`algorithms/knn.py`) — Euclidean distance, majority vote, `k=5`. Distances come from one matrix product using ||a||² − 2ab + ||b||², neighbours are picked with `argpartition`, prediction runs in chunks so memory stays flat on large inputs, and ties break toward the class whose neighbours sit closer. Features are z-scored with the training set's mean and standard deviation, stored at fit time.

Shared plumbing in `algorithms/utils.py`: the CSV loader, standardisation, one-hot encoding, a seeded train/test split, the tercile cut, the confusion matrix and a precision/recall/F1 report.

Two things worth knowing about the setup:

- The target column is never used as a feature. Price tier is predicted without `price`, sales level without `quantity_sold`.
- `k` is chosen on a validation split taken out of the training data, so the test set stays untouched.

## The dataset

`data/dataset.csv`, 2,000 rows and nine columns: `product_id, category, brand, cost, price, discount_pct, quantity_sold, rating, stock`. Sports clothing across nine categories (running shoes, football boots, hoodies, leggings, socks and so on) and five brands. Prices in EGP. No personal data: it is product rows only.

`main.py` checks the file exists and has every required column, and raises instead of inventing anything if it does not.

## Run it

Python 3.9+ with numpy and matplotlib. Tkinter ships with Python on Windows and macOS; on Linux it is a separate package (`sudo apt install python3-tk`).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy matplotlib

python main.py          # opens the GUI
python main.py --cli    # no GUI: runs every combination and writes results/
```

The CLI mode writes all eight result files and prints the comparison for each target.

## The GUI

One Tkinter window, 1250x700, split in two. On the left: the number of products loaded, a dropdown for what to predict, a dropdown for the algorithm (Decision Tree, KNN, KNN — find best k, Compare both), spinboxes for tree depth and k, a Run button, a Save to results/ button, and a monospace log of the report text. On the right: the matplotlib figure, redrawn on every run, with the confusion matrix, the per-class bars or the accuracy-vs-k curve depending on what you ran.

## What is in `results/`

Every file in there is the output of `python main.py --cli` on the committed dataset, kept as evidence that the thing runs. For each target:

- `tree_*` — top feature importances and the confusion matrix, plus the text report and the tree rules
- `knn_*` — per-class precision/recall/F1 and the confusion matrix
- `knn_best_k_*` — validation accuracy for k = 1..25, with the winner marked
- `compare_*` — both models on the same test set, side by side

Re-running the CLI reproduces all sixteen files byte for byte.

## Layout

```
main.py                    entry point, dataset check, GUI or CLI
algorithms/decision_tree.py
algorithms/knn.py
algorithms/pipelines.py    data prep, plots, the four run modes
algorithms/utils.py        io, scaling, split, metrics
gui/interface.py           Tkinter window
data/dataset.csv
results/                   generated plots and reports
docs/ml-from-scratch.pdf   project report
```
