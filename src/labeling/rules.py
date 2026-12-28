"""Deterministic rules applied before the model."""


def is_refund(amount_value: float, status: str | None) -> bool:
    """In the data, refund <=> status 'refunded' <=> positive amount, without exception."""
    return status == "refunded" or amount_value > 0
