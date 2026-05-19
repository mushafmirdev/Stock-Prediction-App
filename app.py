from flask import Flask, render_template, request, jsonify
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
import json
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Load the trained model
model = tf.keras.models.load_model('lstm_model.keras')

SEQUENCE_LENGTH = 60

def fetch_and_predict(ticker):
    # Fetch last 2 years of data
    df = yf.download(ticker, period="2y", progress=False)
    if df.empty:
        return None, "Stock ticker not found."

    close_prices = df['Close'].values.reshape(-1, 1)

    # Scale
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close_prices)

    # Create sequences
    X, y = [], []
    for i in range(SEQUENCE_LENGTH, len(scaled)):
        X.append(scaled[i - SEQUENCE_LENGTH:i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    # Split 80/20
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_test = y[split:]

    # Predict
    predicted_scaled = model.predict(X_test)

    # Inverse transform
    actual    = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    predicted = scaler.inverse_transform(predicted_scaled).flatten()

    # Metrics
    mse      = mean_squared_error(actual, predicted)
    rmse     = float(np.sqrt(mse))
    mae      = float(mean_absolute_error(actual, predicted))
    r2       = float(r2_score(actual, predicted))
    mape     = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    accuracy = round(100 - mape, 2)

    # Dates for test period
    dates = df.index[SEQUENCE_LENGTH + split:].strftime('%Y-%m-%d').tolist()

    # Last 30 days only for chart clarity
    n = min(30, len(dates))

    return {
        "ticker":    ticker.upper(),
        "dates":     dates[-n:],
        "actual":    [round(float(v), 2) for v in actual[-n:]],
        "predicted": [round(float(v), 2) for v in predicted[-n:]],
        "metrics": {
            "mse":      round(float(mse), 4),
            "rmse":     round(rmse, 4),
            "mae":      round(mae, 4),
            "r2":       round(r2, 4),
            "mape":     round(mape, 2),
            "accuracy": accuracy
        },
        "current_price": round(float(close_prices[-1][0]), 2),
        "next_prediction": round(float(predicted[-1]), 2)
    }, None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data   = request.get_json()
    ticker = data.get('ticker', 'AAPL').strip().upper()
    result, error = fetch_and_predict(ticker)
    if error:
        return jsonify({"error": error}), 400
    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True)
