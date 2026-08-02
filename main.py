from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import pickle
import os
import pathlib

# Define the Pydantic model for input validation
class HouseData(BaseModel):
    zipcode: int
    city: str
    state: str
    dateSold: str
    bathrooms: int
    bedrooms: int
    livingArea: float
    homeType: str
    homeStatus: str
    lotArea: float
    lotUnit: str

# Preprocessing functions (mirroring the training pipeline)
def calculate_total_area(df):
    df['lotUnit'] = df['lotUnit'].replace({'acres': 43560.0, 'sqft': 1.0})
    df['lotArea'] = pd.to_numeric(df['lotArea'], errors='coerce')
    df['lotUnit'] = pd.to_numeric(df['lotUnit'], errors='coerce')
    df['totalArea'] = df['lotArea'] * df['lotUnit']
    return df

def create_features(df):
    df['total_rooms'] = df['bedrooms'] + df['bathrooms']
    df['dateSold'] = pd.to_datetime(df['dateSold'])
    df['sale_month'] = df['dateSold'].dt.month
    df['sale_quarter'] = df['dateSold'].dt.quarter
    return df

def encode_features(df, categorical_columns, encoder=None, target_column=None):
    if encoder is None:
        raise ValueError("Encoder is required for this operation")
    df_encoded = encoder.transform(df[categorical_columns])
    df = df.drop(columns=categorical_columns).join(df_encoded)
    return df

def preprocess_data(df, is_train=True, encoder=None):
    df = calculate_total_area(df)
    df = create_features(df)
    categorical_columns = ['state', 'zipcode', 'city', 'homeType', 'homeStatus']
    if encoder is None:
        raise ValueError("Encoder is required for test data preprocessing")
    df = encode_features(df, categorical_columns, encoder=encoder)
    df = df.drop(['dateSold'], axis=1)
    return df, encoder

# Initialize FastAPI app
app = FastAPI()

# Set up CORS middleware if required
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Determine the base directory (adjust as needed)
BASE_DIR = pathlib.Path(__file__).parent

encoder_path = os.path.join(BASE_DIR, "assets", "encoder.pkl")
model_path = os.path.join(BASE_DIR, "assets", "house_price_model.pkl")

# Load the pre-trained encoder and model
with open(encoder_path, "rb") as f:
    encoder = pickle.load(f)
with open(model_path, "rb") as f:
    model = pickle.load(f)

# Keep-alive disabled so Render can auto-sleep this model when idle
# @app.get("/keepalive")
# def keep_alive():
#     return {"status": "ok"}

@app.post("/predict")
def predict(data: HouseData):
    try:
        # Build a DataFrame from the validated input data
        input_data = {
            'zipcode': [data.zipcode],
            'city': [data.city],
            'state': [data.state],
            'dateSold': [data.dateSold],
            'bathrooms': [data.bathrooms],
            'bedrooms': [data.bedrooms],
            'livingArea': [data.livingArea],
            'homeType': [data.homeType],
            'homeStatus': [data.homeStatus],
            'lotArea': [data.lotArea],
            'lotUnit': [data.lotUnit]
        }
        df_test = pd.DataFrame(input_data)
        # Preprocess the input data
        df_test_processed, _ = preprocess_data(df_test, is_train=False, encoder=encoder)
        X_test = df_test_processed
        # Make prediction using the LightGBM model
        prediction = model.predict(X_test)[0]
        return {"prediction": float(prediction)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
