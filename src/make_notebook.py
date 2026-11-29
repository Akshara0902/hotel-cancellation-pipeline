import json
import os

OUT_PATH = "notebooks/01_eda_and_modelling.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.strip("\n").splitlines(True)}


cells = [
    md("""
# Hotel Booking Cancellation: EDA and Model Results

This notebook walks through the main findings of the project:
1. Load the engineered dataset
2. Explore cancellation patterns
3. Review the engineered features
4. Compare the trained models
"""),

    md("## 1. Load the data"),
    code("""
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../data/clean/hotel_features.csv")
print("Rows:", df.shape[0], "| Columns:", df.shape[1])
df.head()
"""),

    md("## 2. Overall cancellation rate"),
    code("""
rate = df["is_canceled"].mean() * 100
print(f"Overall cancellation rate: {rate:.1f}%")

df["is_canceled"].map({0: "Not cancelled", 1: "Cancelled"}).value_counts().plot(
    kind="bar", color=["#2a6f97", "#e76f51"], figsize=(5, 4))
plt.title("Cancelled vs Not Cancelled")
plt.ylabel("Number of bookings")
plt.xticks(rotation=0)
plt.show()
"""),

    md("## 3. Cancellation rate by hotel type"),
    code("""
by_hotel = df.groupby("hotel")["is_canceled"].mean() * 100
by_hotel.plot(kind="bar", color="#2a6f97", figsize=(5, 4))
plt.title("Cancellation Rate by Hotel Type (%)")
plt.ylabel("Cancellation rate (%)")
plt.xticks(rotation=0)
plt.show()
by_hotel.round(1)
"""),

    md("## 4. Cancellation rate by arrival month"),
    code("""
months = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
by_month = df.groupby("arrival_date_month")["is_canceled"].mean() * 100
by_month = by_month.reindex([m for m in months if m in by_month.index])
by_month.plot(kind="bar", color="#2a6f97", figsize=(8, 4))
plt.title("Cancellation Rate by Arrival Month (%)")
plt.ylabel("Cancellation rate (%)")
plt.show()
print("Highest:", by_month.idxmax(), round(by_month.max(), 1), "%")
print("Lowest:", by_month.idxmin(), round(by_month.min(), 1), "%")
"""),

    md("## 5. Cancellation rate by lead time"),
    code("""
bins = [-1, 7, 30, 90, 180, 365, 10000]
labels = ["0-7", "8-30", "31-90", "91-180", "181-365", "365+"]
bucket = pd.cut(df["lead_time"], bins=bins, labels=labels)
by_lead = df.groupby(bucket, observed=True)["is_canceled"].mean() * 100
by_lead.plot(kind="bar", color="#2a6f97", figsize=(7, 4))
plt.title("Cancellation Rate by Lead Time (days before arrival)")
plt.ylabel("Cancellation rate (%)")
plt.xticks(rotation=0)
plt.show()
by_lead.round(1)
"""),

    md("## 6. Cancellation rate by deposit type"),
    code("""
by_dep = df.groupby("deposit_type")["is_canceled"].mean() * 100
by_dep.plot(kind="bar", color="#2a6f97", figsize=(6, 4))
plt.title("Cancellation Rate by Deposit Type (%)")
plt.ylabel("Cancellation rate (%)")
plt.xticks(rotation=0)
plt.show()
by_dep.round(1)
"""),

    md("## 7. Engineered features"),
    code("""
new_cols = ["total_nights", "total_guests", "is_family", "total_price", "season",
            "is_weekend_arrival", "has_previous_cancellation",
            "has_special_requests", "has_agent", "was_on_waiting_list"]
df[new_cols].head(10)
"""),

    md("## 8. Model comparison (tracked with MLflow)"),
    code("""
results = pd.read_csv("../models/model_comparison.csv")
results
"""),
    code("""
results.set_index("model")[["accuracy", "f1", "roc_auc"]].plot(
    kind="bar", figsize=(7, 4))
plt.title("Model Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.show()
best = results.sort_values("f1", ascending=False).iloc[0]
print("Best model:", best["model"], "| F1 =", best["f1"])
"""),

    md("""
## 9. Conclusions

- The charts above show which bookings are most likely to be cancelled.
- Engineered features and a reusable preprocessing pipeline prepared the data for modelling.
- The best model was chosen by F1 score and exported to `models/best_model.pkl`.
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

os.makedirs("notebooks", exist_ok=True)
with open(OUT_PATH, "w") as f:
    json.dump(notebook, f, indent=1)
print("Notebook created:", OUT_PATH)