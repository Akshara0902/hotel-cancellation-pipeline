import os
import pandas as pd

RAW_PATH = "data/raw/hotel_bookings.csv"
CLEAN_PATH = "data/clean/hotel_clean.csv"

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}


def clean_data(df):
    print("Rows at start:", len(df))

    # 1. Remove duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print("Duplicates removed:", before - len(df))

    # 2. Drop columns we should not use
    # company is mostly empty; reservation_status would leak the answer
    df = df.drop(columns=["company", "reservation_status",
                          "reservation_status_date"], errors="ignore")

    # 3. Fill missing values
    print("Missing children:", df["children"].isna().sum())
    print("Missing country:", df["country"].isna().sum())
    print("Missing agent:", df["agent"].isna().sum())
    df["children"] = df["children"].fillna(0).astype(int)
    df["country"] = df["country"].fillna("Unknown")
    df["agent"] = df["agent"].fillna(0).astype(int)

    # 4. Remove impossible rows
    before = len(df)
    total_guests = df["adults"] + df["children"] + df["babies"]
    df = df[total_guests > 0]
    print("Rows with 0 guests removed:", before - len(df))

    before = len(df)
    df = df[df["adr"] >= 0]
    print("Rows with negative price removed:", before - len(df))

    # 5. Fix data types: build a proper arrival date
    df["arrival_month_num"] = df["arrival_date_month"].map(MONTHS)
    df["arrival_date"] = pd.to_datetime(
        dict(year=df["arrival_date_year"],
             month=df["arrival_month_num"],
             day=df["arrival_date_day_of_month"])
    )

    # 6. Tidy text columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    print("Rows at end:", len(df))
    return df


def main():
    os.makedirs("data/clean", exist_ok=True)
    df = pd.read_csv(RAW_PATH)
    df = clean_data(df)
    df.to_csv(CLEAN_PATH, index=False)
    print("Saved clean data to", CLEAN_PATH)


if __name__ == "__main__":
    main()
    