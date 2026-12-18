from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from preprocessing import prepare_data, get_feature_target

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "Bengaluru_House_Data.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download the Kaggle CSV "
            "and save it as dataset/Bengaluru_House_Data.csv"
        )

    df = prepare_data(DATA_PATH)
    X, y = get_feature_target(df)

    categorical = ["area_type", "location"]
    numeric = ["total_sqft", "bath", "balcony", "bhk"]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    candidates = {
        "Random Forest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=250, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        )
    }

    results = []
    best_rmse = float("inf")
    best_pipeline = None
    best_name = None

    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)

        results.append({
            "model": name,
            "MAE_lakhs": round(mae, 3),
            "RMSE_lakhs": round(rmse, 3),
            "R2": round(r2, 4)
        })

        print(f"\n{name}")
        print(f"MAE:  {mae:.3f} lakhs")
        print(f"RMSE: {rmse:.3f} lakhs")
        print(f"R2:   {r2:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_pipeline = pipeline
            best_name = name

    best_pipeline.fit(X, y)
    joblib.dump(best_pipeline, MODEL_DIR / "house_price_model.joblib")

    locations = sorted(df["location"].dropna().unique().tolist())
    area_types = sorted(df["area_type"].dropna().unique().tolist())
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "locations": locations,
            "area_types": area_types,
            "best_model": best_name,
            "currency_unit": "lakhs"
        }, f, indent=2)

    results_df = pd.DataFrame(results).sort_values("RMSE_lakhs")
    results_df.to_csv(MODEL_DIR / "model_comparison.csv", index=False)

    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {MODEL_DIR / 'house_price_model.joblib'}")


if __name__ == "__main__":
    main()
