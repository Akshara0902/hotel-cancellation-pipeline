import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

CLEAN_PATH = "data/clean/hotel_clean.csv"
OUT_DIR = "screenshots"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

sns.set_theme(style="whitegrid")


def save(name):
    plt.tight_layout()
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, dpi=150)
    plt.close()
    print("Saved", path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(CLEAN_PATH)
    findings = []

    # 1. Overall cancellations
    overall = df["is_canceled"].mean() * 100
    counts = df["is_canceled"].map({0: "Not cancelled", 1: "Cancelled"}).value_counts()
    plt.figure(figsize=(6, 4))
    sns.barplot(x=counts.index, y=counts.values, palette=["#4C9F70", "#D9534F"])
    plt.title("Bookings: Cancelled vs Not Cancelled")
    plt.ylabel("Number of bookings")
    save("eda_1_overall_cancellations.png")
    findings.append(f"Overall cancellation rate: {overall:.1f}%")

    # 2. Cancellation rate by month
    by_month = df.groupby("arrival_month_num")["is_canceled"].mean() * 100
    plt.figure(figsize=(9, 4))
    sns.lineplot(x=MONTH_NAMES, y=by_month.values, marker="o", color="#D9534F")
    plt.title("Cancellation Rate by Arrival Month")
    plt.ylabel("Cancellation rate (%)")
    save("eda_2_cancellation_by_month.png")
    findings.append(f"Highest cancellation month: {MONTH_NAMES[by_month.idxmax() - 1]} "
                    f"({by_month.max():.1f}%)")
    findings.append(f"Lowest cancellation month: {MONTH_NAMES[by_month.idxmin() - 1]} "
                    f"({by_month.min():.1f}%)")

    # 3. Cancellation rate by lead time
    labels = ["0-7 days", "8-30", "31-90", "91-180", "181-365", "365+"]
    df["lead_bucket"] = pd.cut(df["lead_time"],
                               bins=[-1, 7, 30, 90, 180, 365, 10000],
                               labels=labels)
    by_lead = df.groupby("lead_bucket", observed=False)["is_canceled"].mean() * 100
    plt.figure(figsize=(8, 4))
    sns.barplot(x=by_lead.index.astype(str), y=by_lead.values, color="#5B8DB8")
    plt.title("Cancellation Rate by Lead Time (days booked in advance)")
    plt.ylabel("Cancellation rate (%)")
    save("eda_3_cancellation_by_lead_time.png")
    findings.append(f"Cancellation rate for bookings made 0-7 days ahead: {by_lead.iloc[0]:.1f}%")
    findings.append(f"Cancellation rate for bookings made 365+ days ahead: {by_lead.iloc[-1]:.1f}%")

    # 4. Top 10 countries
    top = df["country"].value_counts().head(10).index
    by_country = (df[df["country"].isin(top)]
                  .groupby("country")["is_canceled"].mean().sort_values() * 100)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=by_country.values, y=by_country.index, color="#E0A030")
    plt.title("Cancellation Rate: Top 10 Countries by Bookings")
    plt.xlabel("Cancellation rate (%)")
    save("eda_4_cancellation_by_country.png")
    findings.append(f"Top-10 country with highest cancellation rate: "
                    f"{by_country.idxmax()} ({by_country.max():.1f}%)")

    # 5. Customer type and deposit type
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ct = df.groupby("customer_type")["is_canceled"].mean() * 100
    dt = df.groupby("deposit_type")["is_canceled"].mean() * 100
    sns.barplot(x=ct.index, y=ct.values, ax=axes[0], color="#7A6AB0")
    axes[0].set_title("Cancellation Rate by Customer Type")
    axes[0].set_ylabel("Cancellation rate (%)")
    sns.barplot(x=dt.index, y=dt.values, ax=axes[1], color="#3E9AA6")
    axes[1].set_title("Cancellation Rate by Deposit Type")
    axes[1].set_ylabel("")
    save("eda_5_customer_and_deposit.png")
    findings.append(f"Deposit type with highest cancellation rate: "
                    f"{dt.idxmax()} ({dt.max():.1f}%)")

    # 6. Hotel type and average price
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ht = df.groupby("hotel")["is_canceled"].mean() * 100
    adr = df.groupby("hotel")["adr"].mean()
    sns.barplot(x=ht.index, y=ht.values, ax=axes[0], color="#D9534F")
    axes[0].set_title("Cancellation Rate by Hotel")
    axes[0].set_ylabel("Cancellation rate (%)")
    sns.barplot(x=adr.index, y=adr.values, ax=axes[1], color="#4C9F70")
    axes[1].set_title("Average Daily Rate (price) by Hotel")
    axes[1].set_ylabel("Price")
    save("eda_6_hotel_comparison.png")
    findings.append(f"City Hotel cancellation rate: {ht['City Hotel']:.1f}% | "
                    f"Resort Hotel: {ht['Resort Hotel']:.1f}%")

    print("\nKEY FINDINGS")
    print("=" * 50)
    for f in findings:
        print("-", f)
    with open("data/clean/eda_findings.txt", "w") as fh:
        fh.write("\n".join(findings))


if __name__ == "__main__":
    main()