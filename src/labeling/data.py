"""Loading, cleaning and splitting the dataset."""

from pathlib import Path

import pandas as pd

from labeling.config import HOLDOUT_FRACTION, MINOR_TO_MAJOR, TARGET
from labeling.features import normalize_title
from labeling.rules import is_refund


def load_transactions(path: Path) -> pd.DataFrame:
    """Read the CSV, drop duplicated transactions and check the label hierarchy."""
    df = pd.read_csv(path, parse_dates=["created_at"])
    # Some transactions appear twice: same ref_id and content, different transaction_id.
    # Left in, a copy could land in both train and test.
    df = df.drop_duplicates("ref_id")

    labelled = df.dropna(subset=["major_category"])
    expected = labelled[TARGET].map(MINOR_TO_MAJOR)
    if not (expected == labelled["major_category"]).all():
        raise ValueError("minor_category -> major_category no longer matches MINOR_TO_MAJOR")
    return df.sort_values("created_at", kind="stable").reset_index(drop=True)


def modelling_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows the model has to handle, i.e. everything the refund rule does not."""
    refund = [is_refund(a, s) for a, s in zip(df["amount_value"], df["status"], strict=True)]
    return df[~pd.Series(refund, index=df.index)].reset_index(drop=True)


def merchant_key(df: pd.DataFrame) -> pd.Series:
    """Normalised merchant label, used to group rows of the same merchant."""
    return df["title"].map(normalize_title)


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Oldest rows for development, most recent ones for the final test."""
    cut = int(len(df) * (1 - HOLDOUT_FRACTION))
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)
