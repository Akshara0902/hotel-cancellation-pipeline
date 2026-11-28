import sys
import pandas as pd

CLEAN_PATH = "data/clean/hotel_clean.csv"
REPORT_PATH = "data/clean/validation_report.txt"

EXPECTED_COLUMNS = [
    "hotel", "is_canceled", "lead_time", "arrival_date_year",
    "arrival_date_month", "arrival_date_day_of_month", "adults",
    "children", "babies", "country", "adr", "arrival_date",
]


def run_checks(df):
    """Each check is (name, passed, is_critical)."""
    checks = []

    checks.append(("All expected columns are present",
                   all(c in df.columns for c in EXPECTED_COLUMNS), True))

    checks.append(("No missing values anywhere",
                   int(df.isna().sum().sum()) == 0, True))

    checks.append(("is_canceled contains only 0 or 1",
                   set(df["is_canceled"].unique()) <= {0, 1}, True))

    checks.append(("lead_time is never negative",
                   bool((df["lead_time"] >= 0).all()), True))

    checks.append(("Price (adr) is never negative",
                   bool((df["adr"] >= 0).all()), True))

    guests = df["adults"] + df["children"] + df["babies"]
    checks.append(("Every booking has at least 1 guest",
                   bool((guests > 0).all()), True))

    checks.append(("Hotel is only City Hotel or Resort Hotel",
                   set(df["hotel"].unique()) <= {"City Hotel", "Resort Hotel"}, True))

    dates = pd.to_datetime(df["arrival_date"], errors="coerce")
    checks.append(("All arrival dates are valid dates",
                   int(dates.isna().sum()) == 0, True))

    # Warnings only (these do not stop the pipeline)
    checks.append(("No duplicate rows",
                   int(df.duplicated().sum()) == 0, False))

    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    checks.append(("Every booking stays at least 1 night",
                   bool((nights > 0).all()), False))

    return checks


def main():
    df = pd.read_csv(CLEAN_PATH)
    checks = run_checks(df)

    lines = ["VALIDATION REPORT", "=" * 50,
             f"File: {CLEAN_PATH}", f"Rows: {len(df)} | Columns: {df.shape[1]}", ""]
    failed_critical = 0

    for name, passed, critical in checks:
        if passed:
            status = "PASS"
        elif critical:
            status = "FAIL"
            failed_critical += 1
        else:
            status = "WARN"
        lines.append(f"[{status}] {name}")

    lines.append("")
    lines.append("RESULT: " + ("ALL CRITICAL CHECKS PASSED"
                               if failed_critical == 0
                               else f"{failed_critical} CRITICAL CHECK(S) FAILED"))

    report = "\n".join(lines)
    print(report)
    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print("\nReport saved to", REPORT_PATH)

    if failed_critical > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
    