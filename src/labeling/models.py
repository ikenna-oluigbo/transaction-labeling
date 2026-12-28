"""Candidate models. All take raw transaction rows as input."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from labeling.config import SEED
from labeling.features import ENTRY_METHOD, PrepareTransactions, build_encoder, normalize_title


class MerchantLookup(ClassifierMixin, BaseEstimator):
    """Baseline: most frequent category of the merchant, or of the whole set if it is new."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MerchantLookup":
        keys = X["title"].map(normalize_title).to_numpy()
        labels = pd.Series(y).reset_index(drop=True)
        self.classes_ = sorted(labels.unique())
        self.default_ = labels.mode()[0]
        self.table_ = labels.groupby(keys).agg(lambda s: s.mode()[0]).to_dict()
        return self

    def predict(self, X: pd.DataFrame):
        return X["title"].map(normalize_title).map(self.table_).fillna(self.default_).to_numpy()


def _pipeline(classifier, use_context: bool = True) -> Pipeline:
    return Pipeline(
        [
            ("prepare", PrepareTransactions()),
            ("encode", build_encoder(use_context)),
            ("classify", classifier),
        ]
    )


def linear_model(use_context: bool = True, alpha: float = 0.1) -> Pipeline:
    return _pipeline(LogisticRegression(alpha=alpha, max_iter=3000), use_context)


def gradient_boosting(num_leaves: int = 31, n_estimators: int = 200) -> Pipeline:
    """LightGBM on exactly the same features as the linear model."""
    from lightgbm import LGBMClassifier  # only needed for the comparison, not for serving

    return _pipeline(
        LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=0.05,
            num_leaves=num_leaves,
            min_child_samples=10,
            colsample_bytree=0.3,
            random_state=SEED,
            deterministic=True,
            force_row_wise=True,
            n_jobs=2,
            verbose=-1,
        )
    )


class LinearWithTextFallback(ClassifierMixin, BaseEstimator):
    """Text + context model, replaced by a text-only one when the entry method is not usable.

    The first model relies on the entry method. Without it, it misses most cash withdrawals.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearWithTextFallback":
        self.with_context_ = linear_model().fit(X, y)
        self.text_only_ = linear_model(use_context=False).fit(X, y)
        self.known_methods_ = set(X[ENTRY_METHOD].dropna())
        self.classes_ = self.with_context_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probabilities = self.with_context_.predict_proba(X)
        unusable = ~X[ENTRY_METHOD].isin(self.known_methods_).to_numpy()
        if unusable.any():
            probabilities[unusable] = self.text_only_.predict_proba(X[unusable])
        return probabilities

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def final_model() -> LinearWithTextFallback:
    """The model we ship."""
    return LinearWithTextFallback()


CANDIDATES = {
    "Majority class": lambda: DummyClassifier(),
    "Merchant lookup": MerchantLookup,
    "Linear, text only": lambda: linear_model(use_context=False),
    "Linear, text + context (alpha=1)": lambda: linear_model(alpha=1.0),
    "Linear, text + context (alpha=0.1)": linear_model,
    "Linear, text + context (alpha=0.01)": lambda: linear_model(alpha=0.01),
    "Gradient boosting, text + context (31 leaves)": gradient_boosting,
    "Gradient boosting, text + context (7 leaves)": lambda: gradient_boosting(7, 400),
}
