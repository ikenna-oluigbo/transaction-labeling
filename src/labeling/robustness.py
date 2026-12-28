"""Stress tests, on the development period only: hidden fields and rounded amounts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from labeling.compare import make_folds
from labeling.config import DATA_PATH, REPORTS_DIR, TARGET
from labeling.data import load_transactions, modelling_rows, temporal_split
from labeling.features import CATEGORICAL
from labeling.models import final_model, linear_model

MODELS = {"Without fallback": linear_model, "Shipped model": final_model}


def scenarios(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The same transactions, altered in ways a caller or real life could produce."""
    rounded = rows.assign(amount_value=-rows["amount_value"].abs().round().clip(lower=1))
    hidden = {column: None for column in CATEGORICAL}
    return {
        "as sent": rows,
        "optional fields hidden": rows.assign(**hidden),
        "amounts rounded": rounded,
        "both": rounded.assign(**hidden),
    }


def stress_test(dev: pd.DataFrame) -> pd.DataFrame:
    y = dev[TARGET].to_numpy()
    is_atm = y == "atm"
    altered = scenarios(dev)
    rows = []
    for split, folds in make_folds(dev).items():
        for name, make_model in MODELS.items():
            predicted = {scenario: np.empty(len(dev), dtype=object) for scenario in altered}
            for train, test in folds:
                model = make_model().fit(dev.iloc[train], dev[TARGET].iloc[train])
                for scenario, data in altered.items():
                    predicted[scenario][test] = model.predict(data.iloc[test])
            for scenario, labels in predicted.items():
                rows.append(
                    {
                        "split": split,
                        "model": name,
                        "scenario": scenario,
                        "accuracy": accuracy_score(y, labels),
                        "macro_f1": f1_score(y, labels, average="macro", zero_division=0),
                        "atm_recall": (labels[is_atm] == "atm").mean(),
                        "payments_called_atm": int((labels[~is_atm] == "atm").sum()),
                        "payments": int((~is_atm).sum()),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()

    dev, _ = temporal_split(modelling_rows(load_transactions(args.data)))
    results = stress_test(dev).round(4)
    args.reports.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.reports / "robustness.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
