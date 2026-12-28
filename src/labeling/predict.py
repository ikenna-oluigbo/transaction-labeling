"""Classify one transaction: refund rule, then model, then major category lookup."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd

from labeling.config import MINOR_TO_MAJOR, REFUND
from labeling.features import RAW_COLUMNS
from labeling.rules import is_refund


@dataclass(frozen=True)
class Prediction:
    minor_category: str
    major_category: str | None
    confidence: float | None  # None when a rule decided
    source: Literal["rule", "model"]


class Labeler:
    def __init__(self, model, version: str) -> None:
        self.model = model
        self.version = version

    @classmethod
    def load(cls, path: Path) -> "Labeler":
        # joblib files can run code when loaded: only load models you trained or trust.
        return cls(**joblib.load(path))

    def predict(self, transaction: dict[str, Any]) -> Prediction:
        if is_refund(transaction["amount_value"], transaction.get("status")):
            return Prediction(REFUND, MINOR_TO_MAJOR[REFUND], None, "rule")
        row = pd.DataFrame([{column: transaction.get(column) for column in RAW_COLUMNS}])
        probabilities = self.model.predict_proba(row)[0]
        best = probabilities.argmax()
        minor = str(self.model.classes_[best])
        return Prediction(
            minor, MINOR_TO_MAJOR[minor], round(float(probabilities[best]), 4), "model"
        )
