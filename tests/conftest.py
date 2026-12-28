import joblib
import pytest
from fastapi.testclient import TestClient

from labeling import __version__
from labeling.api import app
from labeling.config import DATA_PATH, TARGET
from labeling.data import load_transactions, modelling_rows
from labeling.models import final_model


@pytest.fixture(scope="session")
def transactions():
    return load_transactions(DATA_PATH)


@pytest.fixture(scope="session")
def model_path(transactions, tmp_path_factory):
    """Train a model for the tests, so that they do not depend on the committed one."""
    rows = modelling_rows(transactions)
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    model = final_model().fit(rows, rows[TARGET])
    joblib.dump({"model": model, "version": __version__}, path)
    return path


@pytest.fixture(scope="session")
def client(model_path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MODEL_PATH", str(model_path))
        with TestClient(app) as test_client:
            yield test_client
