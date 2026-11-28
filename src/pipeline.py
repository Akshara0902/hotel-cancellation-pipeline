import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES_PATH = "data/clean/hotel_features.csv"
PIPELINE_PATH = "models/preprocessing_pipeline.pkl"
TARGET = "is_canceled"

# Columns we do NOT give to the model
DROP_COLS = [
    TARGET,
    "arrival_date",        # text date, we already made weekday/season from it
    "arrival_month_num",   # duplicate of the month name
    "agent",               # just an ID number
    "assigned_room_type",  # only known at check-in (data leakage)
]

NUMERIC_COLS = [
    "lead_time", "arrival_date_year", "arrival_date_week_number",
    "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "booking_changes",
    "days_in_waiting_list", "adr", "required_car_parking_spaces",
    "total_of_special_requests", "total_nights", "total_guests",
    "is_family", "total_price", "arrival_weekday", "is_weekend_arrival",
    "has_previous_cancellation", "has_special_requests", "has_agent",
    "was_on_waiting_list",
]

CATEGORY_COLS = [
    "hotel", "arrival_date_month", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type", "deposit_type",
    "customer_type", "season",
]


def build_preprocessor():
    """Numbers: fill gaps + scale. Text: fill gaps + one-hot encode."""
    numeric_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    category_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=100)),
    ])
    return ColumnTransformer([
        ("numbers", numeric_steps, NUMERIC_COLS),
        ("categories", category_steps, CATEGORY_COLS),
    ])


def load_and_split():
    df = pd.read_csv(FEATURES_PATH)
    y = df[TARGET]
    X = df.drop(columns=DROP_COLS)
    X = X[NUMERIC_COLS + CATEGORY_COLS]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def main():
    X_train, X_test, y_train, y_test = load_and_split()
    print("Training rows:", len(X_train), "| Testing rows:", len(X_test))
    print("Input columns:", X_train.shape[1])

    preprocessor = build_preprocessor()
    X_train_ready = preprocessor.fit_transform(X_train)   # learn from train only
    X_test_ready = preprocessor.transform(X_test)

    print("ML-ready training shape:", X_train_ready.shape)
    print("ML-ready testing shape:", X_test_ready.shape)

    os.makedirs("models", exist_ok=True)
    joblib.dump(preprocessor, PIPELINE_PATH)
    print("Saved pipeline to", PIPELINE_PATH)


if __name__ == "__main__":
    main()