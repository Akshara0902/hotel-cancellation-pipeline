import numpy as np
import pandas as pd
from features import add_features
from pipeline import NUMERIC_COLS, CATEGORY_COLS, build_preprocessor


def make_features_df(n=300):
    rng = np.random.default_rng(0)
    data = {c: rng.integers(0, 5, n) for c in NUMERIC_COLS}
    for c in CATEGORY_COLS:
        data[c] = ["A", "B"] * (n // 2)
    return pd.DataFrame(data)


def test_pipeline_output_has_no_missing_values():
    df = make_features_df()
    df.loc[0, "lead_time"] = np.nan        # a missing number
    df.loc[1, "hotel"] = np.nan            # a missing category
    out = build_preprocessor().fit_transform(df[NUMERIC_COLS + CATEGORY_COLS])
    out = out.toarray() if hasattr(out, "toarray") else out
    assert not np.isnan(out).any()


def test_pipeline_gives_same_columns_for_train_and_test():
    df = make_features_df()
    prep = build_preprocessor()
    train = prep.fit_transform(df[NUMERIC_COLS + CATEGORY_COLS].iloc[:200])
    test = prep.transform(df[NUMERIC_COLS + CATEGORY_COLS].iloc[200:])
    assert train.shape[1] == test.shape[1]


def test_pipeline_handles_unseen_category():
    df = make_features_df()
    prep = build_preprocessor()
    prep.fit(df[NUMERIC_COLS + CATEGORY_COLS])
    new = df[NUMERIC_COLS + CATEGORY_COLS].iloc[:5].copy()
    new["country"] = "NEW_COUNTRY"
    assert prep.transform(new).shape[0] == 5


def test_feature_engineering_creates_new_columns():
    df = pd.DataFrame({
        "stays_in_weekend_nights": [1], "stays_in_week_nights": [2],
        "adults": [2], "children": [1], "babies": [0], "adr": [100.0],
        "arrival_date_month": ["July"], "arrival_date": ["2016-07-02"],
        "previous_cancellations": [0], "total_of_special_requests": [1],
        "agent": [5], "days_in_waiting_list": [0],
    })
    out = add_features(df)
    assert out["total_nights"].iloc[0] == 3
    assert out["total_guests"].iloc[0] == 3
    assert out["is_family"].iloc[0] == 1
    assert out["total_price"].iloc[0] == 300.0
    assert out["season"].iloc[0] == "Summer"
    assert out["is_weekend_arrival"].iloc[0] == 1