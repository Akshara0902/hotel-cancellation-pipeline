import os
import sys
import joblib
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "src"))
from pipeline import NUMERIC_COLS, CATEGORY_COLS

DATA_PATH = os.path.join(ROOT, "data", "clean", "hotel_features.csv")
MODEL_PATH = os.path.join(ROOT, "models", "best_model.pkl")
COMPARISON_PATH = os.path.join(ROOT, "models", "model_comparison.csv")

MONTH_ORDER = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]

st.set_page_config(page_title="Hotel Cancellation Dashboard", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def rate_by(df, col):
    """Cancellation rate (%) for each value of a column."""
    return (df.groupby(col)["is_canceled"].mean() * 100).round(1)


df = load_data()

st.title("Hotel Booking Cancellation Dashboard")
st.caption("Explore which bookings get cancelled, compare models, and try a prediction.")

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
hotels = st.sidebar.multiselect("Hotel type", sorted(df["hotel"].unique()),
                                default=sorted(df["hotel"].unique()))
years = st.sidebar.multiselect("Arrival year",
                               sorted(df["arrival_date_year"].unique()),
                               default=sorted(df["arrival_date_year"].unique()))
seasons = st.sidebar.multiselect("Season", sorted(df["season"].unique()),
                                 default=sorted(df["season"].unique()))

view = df[df["hotel"].isin(hotels)
          & df["arrival_date_year"].isin(years)
          & df["season"].isin(seasons)]

if view.empty:
    st.warning("No bookings match these filters. Please select more options.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Overview", "Model results", "Try a prediction"])

# ---------------- Tab 1: Overview ----------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total bookings", f"{len(view):,}")
    c2.metric("Cancellation rate", f"{view['is_canceled'].mean() * 100:.1f}%")
    c3.metric("Average price per night", f"{view['adr'].mean():.0f}")
    c4.metric("Average lead time (days)", f"{view['lead_time'].mean():.0f}")

    left, right = st.columns(2)

    with left:
        st.subheader("Cancellation rate by arrival month (%)")
        by_month = rate_by(view, "arrival_date_month")
        by_month = by_month.reindex([m for m in MONTH_ORDER if m in by_month.index])
        st.bar_chart(by_month)

        st.subheader("Cancellation rate by hotel type (%)")
        st.bar_chart(rate_by(view, "hotel"))

        st.subheader("Cancellation rate by customer type (%)")
        st.bar_chart(rate_by(view, "customer_type"))

    with right:
        st.subheader("Cancellation rate by lead time (%)")
        bins = [-1, 7, 30, 90, 180, 365, 10000]
        labels = ["0-7", "8-30", "31-90", "91-180", "181-365", "365+"]
        lead = pd.cut(view["lead_time"], bins=bins, labels=labels)
        by_lead = (view.groupby(lead, observed=True)["is_canceled"].mean() * 100).round(1)
        st.bar_chart(by_lead)

        st.subheader("Cancellation rate by deposit type (%)")
        st.bar_chart(rate_by(view, "deposit_type"))

        st.subheader("Top 10 countries by cancellation rate (500+ bookings)")
        g = view.groupby("country")["is_canceled"].agg(["mean", "count"])
        g = g[g["count"] >= 500].sort_values("mean", ascending=False).head(10)
        if g.empty:
            st.info("Not enough bookings per country with these filters.")
        else:
            st.bar_chart((g["mean"] * 100).round(1))

# ---------------- Tab 2: Model results ----------------
with tab2:
    st.subheader("Model comparison")
    if os.path.exists(COMPARISON_PATH):
        table = pd.read_csv(COMPARISON_PATH)
        st.dataframe(table, use_container_width=True)
        st.bar_chart(table.set_index("model")[["accuracy", "f1", "roc_auc"]])
        best = table.sort_values("f1", ascending=False).iloc[0]
        st.success(f"Best model: {best['model']} (F1 = {best['f1']:.3f}, "
                   f"accuracy = {best['accuracy']:.3f})")
    else:
        st.info("Run python3 src/train.py first to create the model comparison.")

# ---------------- Tab 3: Try a prediction ----------------
with tab3:
    st.subheader("Predict cancellation for a booking")
    model = load_model()
    if model is None:
        st.info("Run python3 src/train.py first to create the model.")
    else:
        st.write("Pick a booking from the data. The model estimates how likely it is to be cancelled.")
        idx = st.number_input("Booking number", min_value=0,
                              max_value=len(df) - 1, value=0, step=1)
        row = df.iloc[[int(idx)]]
        st.dataframe(row[NUMERIC_COLS[:8] + CATEGORY_COLS[:4]], use_container_width=True)

        prob = model.predict_proba(row[NUMERIC_COLS + CATEGORY_COLS])[0, 1]
        actual = "Cancelled" if row["is_canceled"].iloc[0] == 1 else "Not cancelled"
        p1, p2 = st.columns(2)
        p1.metric("Predicted chance of cancellation", f"{prob * 100:.0f}%")
        p2.metric("What really happened", actual)
        st.caption("Demo only: this booking may have been part of the training data.")