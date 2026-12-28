import pandas as pd
import pytest

from labeling.config import TARGET
from labeling.data import modelling_rows, temporal_split
from labeling.features import PrepareTransactions, normalize_title


def test_duplicates_are_removed(transactions):
    assert transactions["ref_id"].is_unique


def test_refund_rule_matches_the_labels(transactions):
    assert "refund" not in set(modelling_rows(transactions)[TARGET])
    expected = (transactions[TARGET] != "refund").sum()
    assert len(modelling_rows(transactions)) == expected


def test_temporal_split_does_not_overlap(transactions):
    dev, test = temporal_split(transactions)
    assert dev["created_at"].max() <= test["created_at"].min()
    assert len(dev) + len(test) == len(transactions)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("MC DONALD'S", "mc donald s"),
        ("  Café   Époque ", "cafe epoque"),
        ("497208300020536", "0"),
        ("UBER   *ONE MEMBERSHIP", "uber one membership"),
    ],
)
def test_normalize_title(raw, expected):
    assert normalize_title(raw) == expected


@pytest.mark.parametrize(
    ("amount", "method", "expected"),
    [(-20.0, "CHIP", 1), (-20.5, "CHIP", 0), (-20.0, "CHIP_CONTACTLESS", 0), (-20.0, None, 0)],
)
def test_round_amounts_only_count_with_the_chip(amount, method, expected):
    row = {
        "title": "LIDL",
        "amount_value": amount,
        "merchant_pan_entry_method": method,
        "digitalization_type": None,
        "pfm_recurring_frequency": None,
    }
    prepared = PrepareTransactions().fit_transform(pd.DataFrame([row]))
    assert prepared["is_round_chip_amount"].item() == expected
