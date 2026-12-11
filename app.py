import logging
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from model_pipeline import MODEL_PATH, SCALER_PATH, load_model, predict_raw

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model = load_model(MODEL_PATH)
        app.state.scaler = joblib.load(SCALER_PATH)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Model or scaler missing. Run python pipeline_prefect.py --flow train."
        ) from exc
    yield


app = FastAPI(
    title="Churn Prediction API",
    description="Predict customer churn with the trained model.",
    version="1.0.0",
    lifespan=lifespan,
)


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "CreditScore": 650,
                "Gender": 0,
                "Age": 40,
                "Tenure": 5,
                "Balance": 10000,
                "NumOfProducts": 2,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 60000,
            },
        },
    )

    CreditScore: int = Field(ge=0, description="Customer credit score")
    Gender: int = Field(ge=0, le=1, description="0 = Female, 1 = Male")
    Age: int = Field(gt=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0, allow_inf_nan=False)
    NumOfProducts: int = Field(ge=1)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0, allow_inf_nan=False)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict_churn(customer: CustomerFeatures, request: Request):
    try:
        prediction = int(
            predict_raw(
                request.app.state.model,
                request.app.state.scaler,
                customer.model_dump(),
            )[0]
        )
    except Exception as exc:
        logger.exception("Churn prediction failed")
        raise HTTPException(
            status_code=500, detail="The model could not make a prediction."
        ) from exc

    return {
        "prediction": prediction,
        "result": "Customer will leave" if prediction == 1 else "Customer will stay",
    }
