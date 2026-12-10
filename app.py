import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import SCALER_PATH, load_model, predict_raw

# Application configuration
app = FastAPI(
    title="Churn Prediction API",
    description="API for predicting customer churn",
    version="1.0.0",
)

# Load model and scaler only once
try:
    model = load_model()
    scaler = joblib.load(SCALER_PATH)
    print("Model and scaler loaded successfully")

except Exception as e:
    raise RuntimeError(f"Error loading model or scaler: {e}")


# Input schema
class CustomerFeatures(BaseModel):
    CreditScore: int = Field(description="Customer credit score")
    Gender: int = Field(ge=0, le=1, description="0 = Female, 1 = Male")
    Age: int = Field(gt=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)


# Prediction endpoint
@app.post("/predict")
def predict_churn(customer: CustomerFeatures):
    try:
        features = customer.model_dump()

        prediction = predict_raw(model, scaler, features)

        return {
            "prediction": int(prediction[0]),
            "result": (
                "Customer will leave"
                if int(prediction[0]) == 1
                else "Customer will stay"
            ),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
