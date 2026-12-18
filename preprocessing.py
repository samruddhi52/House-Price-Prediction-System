import re
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "area_type", "location", "size", "total_sqft", "bath", "balcony", "price"
}

def parse_sqft(value):
    """Convert a numeric value, range, or common area unit to square feet."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower().replace(",", "")
    # Convert square metres to square feet.
    if "sq. meter" in text or "sq meter" in text or "sqm" in text:
        nums = re.findall(r"\d+(?:\.\d+)?", text)
        return float(nums[0]) * 10.7639 if nums else np.nan

    # Common dataset entries such as '2100 - 2850'.
    nums = re.findall(r"\d+(?:\.\d+)?", text)
    if not nums:
        return np.nan
    values = [float(x) for x in nums]
    return sum(values) / len(values) if len(values) > 1 else values[0]


def prepare_data(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            "Dataset schema does not match the Bengaluru dataset. "
            f"Missing columns: {sorted(missing)}. Found: {list(df.columns)}"
        )

    # Keep only fields used by the model.
    df = df[["area_type", "location", "size", "total_sqft",
             "bath", "balcony", "price"]].copy()

    df["location"] = df["location"].astype("string").str.strip()
    df["area_type"] = df["area_type"].astype("string").str.strip()
    df["bhk"] = pd.to_numeric(
        df["size"].astype("string").str.extract(r"(\d+(?:\.\d+)?)")[0],
        errors="coerce"
    )
    df["total_sqft"] = df["total_sqft"].apply(parse_sqft)
    for col in ["bath", "balcony", "price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop(columns=["size"])
    df = df.dropna(subset=["location", "area_type", "bhk",
                           "total_sqft", "bath", "price"])
    df = df[(df["total_sqft"] > 100) & (df["total_sqft"] < 50000)]
    df = df[(df["bhk"] >= 1) & (df["bhk"] <= 20)]
    df = df[(df["bath"] >= 1) & (df["bath"] <= 20)]
    df = df[(df["price"] > 0) & (df["price"] < 10000)]

    # Group very rare localities into one category to reduce sparse noise.
    location_counts = df["location"].value_counts()
    common_locations = set(location_counts[location_counts >= 10].index)
    df["location"] = df["location"].where(
        df["location"].isin(common_locations), "Other"
    )

    # Remove physically implausible area-per-bedroom records.
    df = df[df["total_sqft"] / df["bhk"] >= 250]

    # Keep balcony as a numeric feature; missing values are imputed in pipeline.
    return df.reset_index(drop=True)


def get_feature_target(df):
    features = df[["area_type", "location", "total_sqft", "bath", "balcony", "bhk"]]
    target = df["price"]
    return features, target
