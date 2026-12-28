"""Compare candidate models by cross-validation."""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

from labeling.config import DATA_PATH, N_FOLDS, REPORTS_DIR, SEED, TARGET
from labeling.data import load_transactions, merchant_key, modelling_rows, temporal_split
from labeling.models import CANDIDATES


def make_folds(dev: pd.DataFrame) -> dict[str, list]:
    """Two ways to split: at random, or with every merchant kept in a single fold."""
    y, groups = dev[TARGET], merchant_key(dev)
    random = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    grouped = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    return {
        "random": list(random.split(dev, y)),
        "new_merchants": list(grouped.split(dev, y, groups)),
    }


def compare(dev: pd.DataFrame) -> pd.DataFrame:
    y, splits = dev[TARGET], make_folds(dev)
    rows = []
    for name, make_model in CANDIDATES.items():
        row, start = {"model": name}, time.perf_counter()
        for split, folds in splits.items():
            predicted = cross_val_predict(make_model(), dev, y, cv=folds)
            hits = predicted == y.to_numpy()
            row[f"{split}_accuracy"] = accuracy_score(y, predicted)
            row[f"{split}_macro_f1"] = f1_score(y, predicted, average="macro", zero_division=0)
            row[f"{split}_accuracy_fold_std"] = float(np.std([hits[t].mean() for _, t in folds]))
        row["seconds"] = round(time.perf_counter() - start, 1)
        rows.append(row)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    # LightGBM names its input columns internally and scikit-learn warns about it on predict.
    warnings.filterwarnings("ignore", message="X does not have valid feature names")

    dev, _ = temporal_split(modelling_rows(load_transactions(args.data)))
    args.reports.mkdir(parents=True, exist_ok=True)
    compare(dev).round(4).to_csv(args.reports / "model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
