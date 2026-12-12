import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DELINQ_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]

RAW_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


class CreditRiskPreprocessor(BaseEstimator, TransformerMixin):
    """Leak-free domain cleaning, imputation, outlier clipping, and feature engineering."""

    def fit(self, X: pd.DataFrame, y=None):
        df = X[RAW_FEATURES].copy()

        # Convert invalid / bureau sentinel codes to NaN before computing train stats
        df["age"] = df["age"].replace(0, np.nan)
        for col in DELINQ_COLS:
            df[col] = df[col].replace([96, 98], np.nan)

        self.medians_ = df.median(numeric_only=True).to_dict()

        # Learn upper clipping thresholds strictly from training data
        self.util_cap_ = float(df["RevolvingUtilizationOfUnsecuredLines"].quantile(0.99))
        self.debt_ratio_cap_ = float(
            df.loc[df["MonthlyIncome"].notna(), "DebtRatio"].quantile(0.99)
        )
        self.income_cap_ = float(df["MonthlyIncome"].quantile(0.99))

        # Estimate monthly debt scale cap cleanly from train fold
        est_debt = np.where(
            df["MonthlyIncome"].isna(),
            df["DebtRatio"],
            df["DebtRatio"] * df["MonthlyIncome"],
        )
        self.est_debt_cap_ = float(pd.Series(est_debt).quantile(0.99))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[RAW_FEATURES].copy()

        # 1. Informative missingness & sentinel flags (before cleaning)
        df["MonthlyIncome_missing"] = df["MonthlyIncome"].isna().astype(float)
        df["NumberOfDependents_missing"] = df["NumberOfDependents"].isna().astype(float)
        df["has_delinq_sentinel"] = (
            df[DELINQ_COLS].isin([96, 98]).any(axis=1).astype(float)
        )

        # 2. Clean invalid age & bureau sentinel codes
        df["age"] = df["age"].replace(0, np.nan)
        for col in DELINQ_COLS:
            df[col] = df[col].replace([96, 98], np.nan)

        # 3. Reconstruct true monthly debt payment (handles missing-income DebtRatio bug)
        est_monthly_debt = np.where(
            df["MonthlyIncome_missing"] == 1.0,
            df["DebtRatio"],
            df["DebtRatio"] * df["MonthlyIncome"],
        )
        df["LogEstMonthlyDebt"] = np.log1p(
            np.clip(est_monthly_debt, 0.0, self.est_debt_cap_)
        )

        # Normalize DebtRatio for rows where income was missing (it stored raw dollars)
        df["DebtRatio"] = np.where(
            df["MonthlyIncome_missing"] == 1.0,
            np.nan,
            df["DebtRatio"],
        )

        # 4. Median imputation using strictly train-fold medians
        for col in RAW_FEATURES:
            df[col] = df[col].fillna(self.medians_[col])

        # 5. Outlier capping using strictly train-fold 99th percentiles
        df["RevolvingUtilizationOfUnsecuredLines"] = df[
            "RevolvingUtilizationOfUnsecuredLines"
        ].clip(0.0, self.util_cap_)
        df["DebtRatio"] = df["DebtRatio"].clip(0.0, self.debt_ratio_cap_)
        df["MonthlyIncome"] = df["MonthlyIncome"].clip(0.0, self.income_cap_)

        # 6. Banking domain feature engineering
        df["TotalPastDue"] = (
            df["NumberOfTime30-59DaysPastDueNotWorse"]
            + df["NumberOfTime60-89DaysPastDueNotWorse"]
            + df["NumberOfTimes90DaysLate"]
        )
        df["WeightedPastDue"] = (
            1.0 * df["NumberOfTime30-59DaysPastDueNotWorse"]
            + 2.0 * df["NumberOfTime60-89DaysPastDueNotWorse"]
            + 3.0 * df["NumberOfTimes90DaysLate"]
        )
        df["IncomePerPerson"] = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1.0)
        df["LogMonthlyIncome"] = np.log1p(df["MonthlyIncome"])

        return df
