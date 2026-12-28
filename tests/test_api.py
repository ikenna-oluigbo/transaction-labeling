import pytest

FULL = {
    "title": "CARREFOUR CITY",
    "amount_value": -23.4,
    "merchant_pan_entry_method": "CHIP_CONTACTLESS",
    "digitalization_type": "apple_pay",
    "status": "completed",
}


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_known_merchant(client):
    response = client.post("/predict", json=FULL)
    assert response.status_code == 200
    body = response.json()
    assert (body["minor_category"], body["major_category"]) == ("supermarkets", "groceries")
    assert body["source"] == "model"
    assert 0 < body["confidence"] <= 1


@pytest.mark.parametrize("change", [{"amount_value": 23.4}, {"status": "refunded"}])
def test_refund_uses_the_rule(client, change):
    body = client.post("/predict", json=FULL | change).json()
    assert body["minor_category"] == "refund"
    assert body["major_category"] is None
    assert body["confidence"] is None
    assert body["source"] == "rule"


def test_unseen_merchant_in_a_known_family(client):
    payload = FULL | {"title": "PHARMACIE DES TILLEULS BLEUS"}
    assert client.post("/predict", json=payload).json()["minor_category"] == "pharmacies"


@pytest.mark.parametrize("amount", [-9, -9.1, -20, -20.5])
@pytest.mark.parametrize("method", ["CHIP_CONTACTLESS", None, "NEW_METHOD"])
def test_round_amount_does_not_turn_a_new_pharmacy_into_an_atm(client, amount, method):
    payload = {
        "title": "PHARMACIE DES TILLEULS",
        "amount_value": amount,
        "merchant_pan_entry_method": method,
    }
    assert client.post("/predict", json=payload).json()["minor_category"] == "pharmacies"


@pytest.mark.parametrize("method", ["CHIP", None])
def test_cash_withdrawal_is_recognised(client, method):
    payload = {
        "title": "RETRAIT DAB",
        "amount_value": -50,
        "merchant_pan_entry_method": method,
        "digitalization_type": "none",
    }
    assert client.post("/predict", json=payload).json()["minor_category"] == "atm"


def test_optional_fields_can_be_omitted(client):
    response = client.post("/predict", json={"title": "NETFLIX.COM", "amount_value": -13.49})
    assert response.status_code == 200
    assert response.json()["minor_category"] == "multimedia"


def test_full_dataset_row_and_unknown_values_are_accepted(client):
    extra = {"member_id": 1, "card_name": "Carte noire", "digitalization_type": "NEW_WALLET"}
    assert client.post("/predict", json=FULL | extra).status_code == 200


@pytest.mark.parametrize("title", ["東京", "!!!", "123456"])
def test_unusual_titles_do_not_crash(client, title):
    assert client.post("/predict", json=FULL | {"title": title}).status_code == 200


@pytest.mark.parametrize(
    "payload",
    [
        {"title": "LIDL"},
        {"amount_value": -5},
        {"title": "   ", "amount_value": -5},
        {"title": "LIDL", "amount_value": "five"},
    ],
)
def test_invalid_payload_is_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("amount", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_non_finite_amount_is_rejected(client, amount):
    response = client.post(
        "/predict",
        content=f'{{"title": "LIDL", "amount_value": {amount}}}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
