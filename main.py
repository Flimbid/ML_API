from fastapi import FastAPI
import pickle
import numpy as np
from pydantic import BaseModel


with open('house_price_model.pkl', 'rb') as f:
    model = pickle.load(f)  

app = FastAPI(title="House Price Prediction API")

class HouseFeatures(BaseModel):
    size_sqft: float
    bedrooms: int

@app.get("/")
def home():
    return {"message": "Welcome to the House Price Prediction API"}

@app.post("/predict")
def predict_price(features: HouseFeatures):
    input_data = np.array([[features.size_sqft, features.bedrooms]])
    predicted_price = model.predict(input_data)
    return {"predicted_price": predicted_price[0]}  

class MultipleHouseFeatures(BaseModel):
    houses: list[HouseFeatures]

@app.post("/predict_multiple")
def predict_multiple_prices(houses: MultipleHouseFeatures):
    predictions = []
    for house in houses.houses:
        input_data = np.array([[house.size_sqft, house.bedrooms]])
        predicted_price = model.predict(input_data)
        predictions.append({"predicted_price": predicted_price[0]})
    return {"predictions": predictions}