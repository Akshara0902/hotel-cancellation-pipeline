import pandas as pd
from clean import clean_data


def make_raw():
    return pd.DataFrame({
        "hotel": ["City Hotel", "City Hotel", "Resort Hotel", "Resort Hotel", "City Hotel"],
        "is_canceled": [0, 0, 1, 0, 1],
        "arrival_date_year": [2016] * 5,
        "arrival_date_month": ["July"] * 5,
        "arrival_date_day_of_month": [1, 1, 2, 3, 4],
        "adults": [2, 2, 1, 0, 2],
        "children": [0, 0, None, 0, 0],
        "babies": [0, 0, 0, 0, 0],
        "country": ["PRT", "PRT", None, "GBR", "FRA"],
        "agent": [9, 9, None, 3, 5],
        "company": [None] * 5,
        "adr": [100.0, 100.0, 80.0, 90.0, -5.0],
        "reservation_status": ["Check-Out"] * 5,
        "reservation_status_date": ["2016-07-05"] * 5,
    })


def test_duplicates_are_removed():
    out = clean_data(make_raw())
    assert not out.duplicated().any()


def test_missing_values_are_filled():
    out = clean_data(make_raw())
    assert out["children"].isna().sum() == 0
    assert out["country"].isna().sum() == 0
    assert out["agent"].isna().sum() == 0


def test_zero_guest_rows_are_removed():
    out = clean_data(make_raw())
    guests = out["adults"] + out["children"] + out["babies"]
    assert (guests > 0).all()


def test_negative_price_rows_are_removed():
    out = clean_data(make_raw())
    assert (out["adr"] >= 0).all()


def test_leaky_and_empty_columns_are_dropped():
    out = clean_data(make_raw())
    assert "reservation_status" not in out.columns
    assert "company" not in out.columns


def test_arrival_date_is_created():
    out = clean_data(make_raw())
    assert pd.api.types.is_datetime64_any_dtype(out["arrival_date"])