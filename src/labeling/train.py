"""Test the chosen model once on the most recent period, then refit on everything and save it."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from labeling import __version__
from labeling.config import DATA_PATH, MODEL_PATH, REPORTS_DIR, SEED, TARGET
from labeling.data import load_transactions, merchant_key, modelling_rows, temporal_split
from labeling.features import CATEGORICAL
from labeling.models import MerchantLookup, final_model


def scores(y, predicted) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro", zero_division=0),
    }


def bootstrap_interval(hits: np.ndarray, n: int = 2000) -> list[float]:
    """95% interval on accuracy, resampling transactions."""
    rng = np.random.default_rng(SEED)
    means = rng.choice(hits, size=(n, len(hits))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def evaluate(dev: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    y = test[TARGET].to_numpy()
    model = final_model().fit(dev, dev[TARGET])
    probabilities = model.predict_proba(test)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    hits = predicted == y

    dev_keys, test_keys = merchant_key(dev), merchant_key(test)
    known = test_keys.isin(dev_keys).to_numpy()
    usual = test_keys.map(dev.groupby(dev_keys)[TARGET].agg(lambda s: s.mode()[0])).to_numpy()

    # What a caller sending only the two required fields would get.
    minimal = test.copy()
    minimal[CATEGORICAL] = None

    lookup = MerchantLookup().fit(dev, dev[TARGET]).predict(test)
    metrics = {
        "n_dev": len(dev),
        "n_test": len(test),
        "test_starts_at": test["created_at"].min().isoformat(),
        "model": scores(y, predicted),
        "accuracy_95_interval": bootstrap_interval(hits),
        "merchant_lookup_baseline": scores(y, lookup),
        "known_merchants": {"n": int(known.sum()), "accuracy": hits[known].mean()},
        "new_merchants": {"n": int((~known).sum()), "accuracy": hits[~known].mean()},
        "optional_fields_missing": scores(y, model.predict(minimal)),
        "errors": {
            "n": int((~hits).sum()),
            "predicted_the_usual_label_of_the_merchant": int((~hits & (predicted == usual)).sum()),
        },
        "confidence": [
            {
                "threshold": t,
                "coverage": (confidence >= t).mean(),
                "accuracy": hits[confidence >= t].mean(),
            }
            for t in (0.0, 0.5, 0.7, 0.8, 0.9)
        ],
        "per_class": classification_report(y, predicted, output_dict=True, zero_division=0),
    }
    predictions = pd.DataFrame(
        {
            "title": test["title"],
            "amount_value": test["amount_value"],
            "actual": y,
            "predicted": predicted,
            "usual_label": usual,
            "confidence": confidence.round(3),
        }
    )
    return metrics, predictions


def _round(value):
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v) for v in value]
    return round(float(value), 4) if isinstance(value, (float, np.floating)) else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()

    rows = modelling_rows(load_transactions(args.data))
    metrics, predictions = evaluate(*temporal_split(rows))
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "test_metrics.json").write_text(json.dumps(_round(metrics), indent=2) + "\n")       # results to reports folder
    predictions.to_csv(args.reports / "test_predictions.csv", index=False)

    # The shipped model also learns from the test period: those are the most recent merchants.
    model = final_model().fit(rows, rows[TARGET])
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "version": __version__}, args.model, compress=3)

    summary = {k: v for k, v in metrics.items() if k not in ("per_class", "confidence")}
    print(json.dumps(_round(summary), indent=2))
    print(f"Model saved to {args.model}")


if __name__ == "__main__":
    main()
