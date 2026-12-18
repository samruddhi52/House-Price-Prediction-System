# House Price Prediction System

An end-to-end machine learning project that estimates Bengaluru residential property prices from property features.

## Features
- Dataset cleaning and exploratory analysis-ready preprocessing
- Feature engineering for BHK and square-foot area
- Random Forest and Extra Trees model comparison
- Evaluation with MAE, RMSE and R²
- Streamlit prediction interface

## Dataset
Download the Bengaluru House Price dataset from:
https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data

Place the CSV at:
`dataset/Bengaluru_House_Data.csv`

The CSV is not included in this repository. Follow the dataset's Kaggle license and terms.

## Setup (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train and evaluate
```powershell
python train.py
```

This creates:
- `models/house_price_model.joblib`
- `models/metadata.json`
- `models/model_comparison.csv`

## Run the web app
```powershell
streamlit run app.py
```

## Input features
- Area type
- Location
- Total area (sq. ft.)
- BHK
- Bathrooms
- Balconies

## Important limitations
- This is a learning project and not a professional valuation tool.
- Predictions reflect patterns in the historical dataset and may not represent current market prices.
- Model metrics must be measured on the downloaded dataset; do not claim a particular accuracy before running evaluation.
- Rare localities are grouped as `Other`; new locations not seen during training may have reduced prediction quality.
