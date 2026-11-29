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
        "## Results",
        f"- Total bookings analysed: {len(df):,}",
        f"- Overall cancellation rate: {overall:.1f}%",
        f"- Best model: {best['model']} (F1 = {best['f1']:.3f}, "
        f"accuracy = {best['accuracy']:.3f}, ROC-AUC = {best['roc_auc']:.3f})",
        "- Key insights:",
        f"  - {by_hotel.idxmax()} has the higher cancellation rate "
        f"({by_hotel.max():.1f}%) compared with {by_hotel.idxmin()} ({by_hotel.min():.1f}%).",
        f"  - Cancellations are highest for {by_month.idxmax()} arrivals "
        f"({by_month.max():.1f}%) and lowest for {by_month.idxmin()} ({by_month.min():.1f}%).",
        f"  - Bookings made 30 days or less ahead cancel {short:.1f}% of the time, "
        f"versus {long_:.1f}% for bookings made more than 180 days ahead.",
        f"  - Deposit type '{by_deposit.idxmax()}' has the highest cancellation rate "
        f"({by_deposit.max():.1f}%).",
        "",
        "### Model comparison",
        "",
        table.to_markdown(index=False) if _has_tabulate() else _simple_table(table),
        "",
    ]
    return "\n".join(lines) + "\n"


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def _simple_table(table):
    header = "| " + " | ".join(table.columns) + " |"
    divider = "|" + "|".join(["---"] * len(table.columns)) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in table.values]
    return "\n".join([header, divider] + rows)


def main():
    with open(README_PATH, encoding="utf-8") as f:
        text = f.read()

    new_results = build_results()
    pattern = r"## Results.*?(?=## Tools Used)"

    if re.search(pattern, text, flags=re.S):
        text = re.sub(pattern, lambda m: new_results, text, flags=re.S)
    elif "## Results" in text:
        text = re.sub(r"## Results.*", lambda m: new_results, text, flags=re.S)
    else:
        text = text.rstrip() + "\n\n" + new_results

    with open(README_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print("README.md Results section updated.\n")
    print(new_results)


if __name__ == "__main__":
    main()