from fastapi import FastAPI, HTTPException
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import requests

app = FastAPI()

# Load both models and scalers at startup
models = {
    "AAPL": load_model('stock_model.h5'),
    "GOOGL": load_model('google_model.h5')
}

scalers = {
    "AAPL": pickle.load(open('scaler.pkl', 'rb')),
    "GOOGL": pickle.load(open('googlescaler.pkl', 'rb'))
}

API_KEY = "e73dca7a484d1f3c5236704cf997d6430c899534"

TICKER_MAP = {
    "AAPL": "AAPL",
    "GOOGL": "GOOGL"
}


@app.get("/predict/{company}")
def predict(company: str):
    ticker = company.upper()

    if ticker not in models:
        raise HTTPException(
            status_code=400,
            detail=f"'{ticker}' not supported. Choose from: {list(models.keys())}"
        )

    url = f"https://api.tiingo.com/tiingo/daily/{ticker}/prices"
    headers = {"Authorization": f"Token {API_KEY}"}
    params = {"startDate": "2015-04-20", "endDate": "2026-04-20"}

    response = requests.get(url, headers=headers, params=params)
    data = response.json()

    closes = [d['close'] for d in data]
    last_100 = np.array(closes[-100:]).reshape(-1, 1)
    last_100_scaled = scalers[ticker].transform(last_100)
    temp_input = last_100_scaled.flatten().tolist()

    lst_output = []
    for i in range(30):
        x_input = np.array(temp_input[-100:]).reshape(1, 100, 1)
        yhat = models[ticker].predict(x_input, verbose=0)
        yhat_inverse = scalers[ticker].inverse_transform(yhat)
        temp_input.extend(yhat[0].tolist())
        lst_output.append(round(float(yhat_inverse[0][0]), 2))

    return lst_output
