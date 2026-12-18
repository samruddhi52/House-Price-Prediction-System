from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"

st.set_page_config(page_title="House Price Predictor", page_icon="🏡", layout="centered")

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata

st.title("🏡 Bengaluru House Price Prediction")
st.write("Estimate a property's price using a machine learning model.")
st.caption("This is an educational estimate based on historical dataset patterns, not a formal property valuation.")

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("Trained model files were not found. Run `python train.py` first.")
    st.stop()

model, metadata = load_assets()

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        location = st.selectbox("Location", metadata["locations"])
        area_type = st.selectbox("Area type", metadata["area_types"])
        sqft = st.number_input("Total area (square feet)", min_value=100.0,
                               max_value=50000.0, value=1200.0, step=50.0)
    with col2:
        bhk = st.number_input("Bedrooms (BHK)", min_value=1, max_value=20, value=2, step=1)
        bath = st.number_input("Bathrooms", min_value=1, max_value=20, value=2, step=1)
        balcony = st.number_input("Balconies", min_value=0, max_value=10, value=1, step=1)

    submitted = st.form_submit_button("Predict House Price", type="primary")

if submitted:
    input_df = pd.DataFrame([{
        "area_type": area_type,
        "location": location,
        "total_sqft": sqft,
        "bath": bath,
        "balcony": balcony,
        "bhk": bhk
    }])
    prediction = float(model.predict(input_df)[0])
    st.success(f"Estimated price: ₹{prediction:.2f} lakh")
    st.info(f"Approximately ₹{prediction * 100000:,.0f}")
    st.caption(f"Model selected during training: {metadata.get('best_model', 'Unknown')}")

st.divider()
st.subheader("About this project")
st.write(
    "The application uses property area, locality, area type, bedrooms, "
    "bathrooms and balconies. The model was trained on historical Bengaluru "
    "housing data. Actual market prices can differ."
)
