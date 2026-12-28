"""HTTP API: one transaction in, its predicted category out."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from labeling import __version__
from labeling.config import MODEL_PATH
from labeling.predict import Labeler


class Transaction(BaseModel):
    """Only title and amount_value are required; other dataset columns are accepted and ignored.

    Send merchant_pan_entry_method when you have it: without it, only the title is used.
    """

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "example": {
                "title": "CARREFOUR CITY",
                "amount_value": -23.4,
                "merchant_pan_entry_method": "CHIP_CONTACTLESS",
                "digitalization_type": "apple_pay",
                "status": "completed",
            }
        },
    )

    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
    amount_value: float = Field(
        allow_inf_nan=False, description="Signed amount: negative for a payment"
    )
    merchant_pan_entry_method: str | None = None
    digitalization_type: str | None = None
    pfm_recurring_frequency: str | None = None
    status: str | None = None


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    minor_category: str
    major_category: str | None = Field(description="null for refunds, as in the dataset")
    confidence: float | None = Field(description="Model probability, null when a rule decided")
    source: Literal["rule", "model"]
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Loaded once, at startup: a missing model stops the service instead of failing requests.
    app.state.labeler = Labeler.load(Path(os.environ.get("MODEL_PATH", MODEL_PATH)))
    yield


app = FastAPI(title="Transaction labeling", version=__version__, lifespan=lifespan)


@app.exception_handler(RequestValidationError)
def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    # FastAPI's default handler echoes the invalid input, which crashes on NaN and infinity.
    detail = [{k: e[k] for k in ("type", "loc", "msg")} for e in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    return {"status": "ok", "model_version": request.app.state.labeler.version}


@app.post("/predict")
def predict(transaction: Transaction, request: Request) -> PredictionResponse:
    labeler: Labeler = request.app.state.labeler
    prediction = labeler.predict(transaction.model_dump())
    return PredictionResponse(**vars(prediction), model_version=labeler.version)
