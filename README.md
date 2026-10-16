# LSTM Stock Price Predictor — Flask App
**SZABIST ANN Lab | BS(AI)-5A | Mushaf Ali & Mudassir Rahim**

---

## Project Structure
```
stock_app/
├── app.py                  ← Flask backend
├── requirements.txt        ← Python dependencies
|__ dataset.csv
├── templates/
│   └── index.html          ← Frontend UI
└── lstm_model.keras    ← Your trained model (paste here)
```

---

## Setup & Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Place your model
Copy your downloaded `lstm_model.keras` into the `model/` folder.

### Step 3 — Run the app
```bash
python app.py
```

### Step 4 — Open in browser
```
http://127.0.0.1:5000
```

---

## Features
- Enter any stock ticker (AAPL, GOOGL, TSLA, MSFT...)
- Fetches last 2 years of data automatically via yfinance
- Runs LSTM prediction
- Displays: Accuracy, RMSE, MAE, R², MAPE, MSE
- Interactive chart: Actual vs Predicted (last 30 days)

---

## Notes
- Make sure your model was trained with sequence_length = 60
- If your sequence length was different, update `SEQUENCE_LENGTH` in `app.py`
