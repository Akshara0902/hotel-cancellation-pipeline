import re
import pandas as pd

README_PATH = "README.md"
FEATURES_PATH = "data/clean/hotel_features.csv"
COMPARISON_PATH = "models/model_comparison.csv"


def build_results():
    df = pd.read_csv(FEATURES_PATH)
    table = pd.read_csv(COMPARISON_PATH)

    overall = df["is_canceled"].mean() * 100
    best = table.sort_values("f1", ascending=False).iloc[0]

    by_hotel = df.groupby("hotel")["is_canceled"].mean() * 100
    by_month = df.groupby("arrival_date_month")["is_canceled"].mean() * 100
    by_deposit = df.groupby("deposit_type")["is_canceled"].mean() * 100
    short = df[df["lead_time"] <= 30]["is_canceled"].mean() * 100
    long_ = df[df["lead_time"] > 180]["is_canceled"].mean() * 100

    lines = [
        "## Results
- Total bookings analysed: 87,229
- Overall cancellation rate: 27.5%
- Best model: XGBoost (F1 = 0.686, accuracy = 0.839, ROC-AUC = 0.903)
- Key insights:
  - City Hotel has the higher cancellation rate (30.1%) compared with Resort Hotel (23.5%).
  - Cancellations are highest for August arrivals (32.2%) and lowest for November (21.2%).
  - Bookings made 30 days or less ahead cancel 16.4% of the time, versus 39.7% for bookings made more than 180 days ahead.
  - Deposit type 'Non Refund' has the highest cancellation rate (94.7%).

### Model comparison

| model | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|
| LogisticRegression | 0.7993 | 0.6921 | 0.4877 | 0.5722 | 0.8464 |
| RandomForest | 0.8352 | 0.7662 | 0.5775 | 0.6586 | 0.8998 |
| XGBoost | 0.8385 | 0.7385 | 0.6397 | 0.6856 | 0.9026 |

## Tools Used)"
    if not re.search(pattern, text, flags=re.S):
        raise SystemExit("Could not find the Results and Tools Used headings in README.md")

    text = re.sub(pattern, lambda m: new_results, text, flags=re.S)
    with open(README_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print("README.md Results section updated.\n")
    print(new_results)


if __name__ == "__main__":
    main()