"""Constants shared by training, evaluation and serving."""

from pathlib import Path

DATA_PATH = Path("data/transactions.csv")
MODEL_PATH = Path("artifacts/model.joblib")
REPORTS_DIR = Path("reports")

SEED = 42
N_FOLDS = 5
HOLDOUT_FRACTION = 0.2

TARGET = "minor_category"
REFUND = "refund"

# Each minor category has exactly one major category in the data (checked in data.py), so we
# predict the minor one and look the major one up. The two can then never contradict each other.
# Refunds have no major category in the dataset: we return None rather than invent one.
MINOR_TO_MAJOR: dict[str, str | None] = {
    "supermarkets": "groceries",
    "multimedia": "entertainment",
    "betting": "entertainment",
    "restaurants": "restaurants_bars_cafes",
    "tolls_gas_stations": "transportation",
    "transport_means": "transportation",
    "atm": "finance",
    "hairdresser": "self_care",
    "pharmacies": "self_care",
    "others_shopping": "shopping",
    "travel_means": "travel",
    REFUND: None,
}
