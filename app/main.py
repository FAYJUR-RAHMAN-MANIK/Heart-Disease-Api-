from fastapi import FastAPI
import numpy as np
import joblib

from app.schemas import HeartData

app = FastAPI()

# Load model
model = joblib.load("model/heart_model.joblib")

@app.get("/")
def home():
    return {"message": "Heart Disease Prediction API"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/info")
def info():
    return {"model": "Random Forest"}

@app.post("/predict")
def predict(data: HeartData):

    features = np.array([[
        data.age,
        data.sex,
        data.cp,
        data.trestbps,
        data.chol,
        data.fbs,
        data.restecg,
        data.thalach,
        data.exang,
        data.oldpeak,
        data.slope,
        data.ca,
        data.thal
    ]])

    prediction = model.predict(features)[0]

    return {
        "heart_disease": bool(prediction)
    }