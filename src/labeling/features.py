"""Feature preparation, saved inside the model so training and serving cannot drift apart."""

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ENTRY_METHOD = "merchant_pan_entry_method"
CATEGORICAL = [ENTRY_METHOD, "digitalization_type", "pfm_recurring_frequency"]
NUMERIC = ["log_amount", "is_round_chip_amount"]
RAW_COLUMNS = ["title", "amount_value", *CATEGORICAL]


def normalize_title(title: str) -> str:
    """Lowercase, strip accents and punctuation, and replace each run of digits with '0'.

    Digits are masked, not removed: some ATM labels contain nothing but a terminal number.
    """
    text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\d+", " 0 ", text)
    return re.sub(r"[^a-z0]+", " ", text).strip()


class PrepareTransactions(TransformerMixin, BaseEstimator):
    """Turn raw transaction columns into clean model columns."""

    def fit(self, X: pd.DataFrame, y=None) -> "PrepareTransactions":
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        amount = X["amount_value"].abs()
        out = pd.DataFrame(index=X.index)
        out["text"] = X["title"].map(normalize_title)
        out["log_amount"] = np.log1p(amount)  # a few amounts are absurdly large
        # Whole euros suggest a cash withdrawal, but only when the chip was read. Without that
        # condition, any new merchant with a round amount tends to be classified as an ATM.
        out["is_round_chip_amount"] = ((amount % 1 == 0) & (X[ENTRY_METHOD] == "CHIP")).astype(
            float
        )
        for column in CATEGORICAL:
            # An empty recurrence is the normal case, so "missing" is a value like any other.
            out[column] = X[column].astype(object).where(X[column].notna(), "missing")
        return out


def build_encoder(use_context: bool = True) -> ColumnTransformer:
    """Character n-grams of the label, plus amount and payment context if requested."""
    # Character n-grams cope with spelling variants: MC DONALD S, MAC DONALD'S, MCDONALDS...
    ngrams = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    blocks = [("text", ngrams, "text")]
    if use_context:
        blocks += [
            ("numeric", StandardScaler(), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    return ColumnTransformer(blocks)
