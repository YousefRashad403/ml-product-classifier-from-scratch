"""Entry point.
  python main.py          -> opens the GUI
  python main.py --cli    -> runs the algorithms and saves results/ (no GUI)

This project works on a fixed dataset file: data/dataset.csv
No data is generated or simulated - the file must already exist and contain
the required columns (see REQUIRED below).
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from algorithms.utils import load_dataset
from algorithms import pipelines

DATA_PATH = os.path.join(ROOT, "data", "dataset.csv")
RESULTS = os.path.join(ROOT, "results")
REQUIRED = {"product_id", "category", "brand", "cost", "price",
            "discount_pct", "quantity_sold", "rating", "stock"}


def ensure_dataset():
    """Make sure data/dataset.csv exists and has the required columns.
    Raises an error instead of generating/faking any data."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}.\n"
            "Place the dataset file at data/dataset.csv before running the project."
        )
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        header = set(next(csv.reader(f), []))
    missing = REQUIRED - header
    if missing:
        raise ValueError(
            f"data/dataset.csv is missing required column(s): {sorted(missing)}\n"
            f"Required columns: {sorted(REQUIRED)}"
        )


def main():
    ensure_dataset()
    data = load_dataset(DATA_PATH)

    if "--cli" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        for target in pipelines.TARGETS:
            tag = target.lower().replace(" ", "_")
            jobs = {f"tree_{tag}": pipelines.run_tree(data, target),
                    f"knn_{tag}": pipelines.run_knn(data, target),
                    f"knn_best_k_{tag}": pipelines.run_best_k(data, target),
                    f"compare_{tag}": pipelines.run_compare(data, target)}
            for name, (fig, text) in jobs.items():
                pipelines.save_result(name, fig, text, RESULTS)
            print("=" * 60); print(jobs[f"compare_{tag}"][1].split("--- Decision")[0])
        print("Saved to", RESULTS)
    else:
        from gui.interface import launch
        launch(data, RESULTS)


if __name__ == "__main__":
    main()
