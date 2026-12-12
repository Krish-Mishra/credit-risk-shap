import pandas as pd

DATA_PATH = "data/raw/cs-training.csv"
TARGET = "SeriousDlqin2yrs"

df = pd.read_csv(DATA_PATH)
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

print("=" * 60)
print(f"SHAPE: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("=" * 60)

# 1. Target imbalance
target_counts = df[TARGET].value_counts()
default_rate = df[TARGET].mean() * 100
print("\n1. TARGET DISTRIBUTION (SeriousDlqin2yrs):")
print(f"   Non-Default (0): {target_counts[0]:,}")
print(f"   Default     (1): {target_counts[1]:,} ({default_rate:.2f}% positive rate)")

# 2. Missing values + whether missingness correlates with default
print("\n2. MISSING VALUES & DEFAULT RATE BY MISSINGNESS:")
missing = df.isna().sum()
missing = missing[missing > 0]
for col, count in missing.items():
    pct = (count / len(df)) * 100
    rate_missing = df.loc[df[col].isna(), TARGET].mean() * 100
    rate_present = df.loc[df[col].notna(), TARGET].mean() * 100
    print(
        f"   {col}: {count:,} missing ({pct:.2f}%) | "
        f"Default rate when missing: {rate_missing:.2f}% vs present: {rate_present:.2f}%"
    )

# 3. Domain anomalies & sentinel codes
print("\n3. BANKING DATA ANOMALIES:")
print(f"   age == 0 rows: {(df['age'] == 0).sum()} | min age: {df['age'].min()} | max age: {df['age'].max()}")

delinq_cols = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
for col in delinq_cols:
    c96 = (df[col] == 96).sum()
    c98 = (df[col] == 98).sum()
    rate_sentinel = df.loc[df[col].isin([96, 98]), TARGET].mean() * 100
    print(f"   {col}: code 96={c96}, code 98={c98} | Default rate on 96/98 rows: {rate_sentinel:.2f}%")

util_gt_1 = (df["RevolvingUtilizationOfUnsecuredLines"] > 1).sum()
util_p99 = df["RevolvingUtilizationOfUnsecuredLines"].quantile(0.99)
print(
    f"   RevolvingUtilization > 1.0: {util_gt_1:,} rows | "
    f"99th pct: {util_p99:.3f} | max: {df['RevolvingUtilizationOfUnsecuredLines'].max():,.1f}"
)

debt_gt_2 = (df["DebtRatio"] > 2).sum()
debt_p99 = df["DebtRatio"].quantile(0.99)
debt_missing_inc = df.loc[df["MonthlyIncome"].isna(), "DebtRatio"].median()
debt_present_inc = df.loc[df["MonthlyIncome"].notna(), "DebtRatio"].median()
print(
    f"   DebtRatio > 2.0: {debt_gt_2:,} rows | 99th pct: {debt_p99:,.1f} | "
    f"median when income missing: {debt_missing_inc:,.1f} vs present: {debt_present_inc:.3f}"
)

# 4. Duplicate check
print(f"\n4. EXACT DUPLICATE ROWS: {df.duplicated().sum():,}")

# 5. Quick numeric summary
print("\n5. QUANTILE SUMMARY (50%, 95%, 99%, Max):")
summary = df.describe(percentiles=[0.5, 0.95, 0.99]).T[["min", "50%", "95%", "99%", "max"]]
print(summary.round(2).to_string())
