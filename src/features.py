import pandas as pd

CLEAN_PATH = "data/clean/hotel_clean.csv"
FEATURES_PATH = "data/clean/hotel_features.csv"

SEASONS = {
    "December": "Winter", "January": "Winter", "February": "Winter",
    "March": "Spring", "April": "Spring", "May": "Spring",
    "June": "Summer", "July": "Summer", "August": "Summer",
    "September": "Autumn", "October": "Autumn", "November": "Autumn",
}


def add_features(df):
    df = df.copy()

    # Stay details
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["is_family"] = ((df["children"] + df["babies"]) > 0).astype(int)

    # Money
    df["total_price"] = df["adr"] * df["total_nights"]

    # Time
    df["season"] = df["arrival_date_month"].map(SEASONS)
    arrival = pd.to_datetime(df["arrival_date"])
    df["arrival_weekday"] = arrival.dt.dayofweek
    df["is_weekend_arrival"] = (arrival.dt.dayofweek >= 5).astype(int)

    # Guest history and requests
    df["has_previous_cancellation"] = (df["previous_cancellations"] > 0).astype(int)
    df["has_special_requests"] = (df["total_of_special_requests"] > 0).astype(int)
    df["has_agent"] = (df["agent"] != 0).astype(int)
    df["was_on_waiting_list"] = (df["days_in_waiting_list"] > 0).astype(int)

    return df


def main():
    df = pd.read_csv(CLEAN_PATH)
    print("Columns before:", df.shape[1])
    df = add_features(df)
    print("Columns after:", df.shape[1])

    new_cols = ["total_nights", "total_guests", "is_family", "total_price",
                "season", "arrival_weekday", "is_weekend_arrival",
                "has_previous_cancellation", "has_special_requests",
                "has_agent", "was_on_waiting_list"]
    print("\nNew features created:")
    for c in new_cols:
        print(" -", c)

    print("\nPreview of new features:")
    print(df[new_cols].head().to_string())

    df.to_csv(FEATURES_PATH, index=False)
    print("\nSaved to", FEATURES_PATH)


if __name__ == "__main__":
    main()