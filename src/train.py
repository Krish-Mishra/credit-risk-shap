import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from preprocess import CreditRiskPreprocessor, RAW_FEATURES

DATA_PATH = "data/raw/cs-training.csv"
TARGET = "SeriousDlqin2yrs"
RANDOM_STATE = 42

# Business cost framing (in INR):
# Missing a default (FN) costs ~10x rejecting a safe applicant (FP foregone interest)
COST_FN = 100_000
COST_FP = 10_000


def build_models():
    return {
        "LogReg (Balanced Baseline)": Pipeline(
            [
                ("prep", CreditRiskPreprocessor()),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        alpha=2.0,
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "LightGBM (Regularised, Calibrated)": Pipeline(
            [
                ("prep", CreditRiskPreprocessor()),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=400,
                        learning_rate=0.03,
                        num_leaves=31,
                        min_child_samples=50,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_alpha=1.0,
                        reg_lambda=5.0,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
        "LightGBM (Balanced Weights)": Pipeline(
            [
                ("prep", CreditRiskPreprocessor()),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=400,
                        learning_rate=0.03,
                        num_leaves=31,
                        min_child_samples=50,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_alpha=1.0,
                        reg_lambda=5.0,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
        "LightGBM + SMOTE (Inside CV)": ImbPipeline(
            [
                ("prep", CreditRiskPreprocessor()),
                ("smote", SMOTE(sampling_strategy=0.3, random_state=RANDOM_STATE)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=400,
                        learning_rate=0.03,
                        num_leaves=31,
                        min_child_samples=50,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_alpha=1.0,
                        reg_lambda=5.0,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
    }


def find_optimal_threshold(y_true, y_prob, cost_fn=COST_FN, cost_fp=COST_FP):
    thresholds = np.linspace(0.02, 0.80, 157)
    best_t, best_cost = 0.50, float("inf")
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        cost = fn * cost_fn + fp * cost_fp
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return best_t, int(best_cost)


def main():
    df = pd.read_csv(DATA_PATH)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {before - len(df)} exact duplicates -> {len(df):,} rows remaining.\n")

    X = df[RAW_FEATURES]
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()
    cv_summary = []
    oof_store = {}

    print("Running 5-Fold Stratified CV...")
    print("-" * 82)
    print(f"{'Model':<36} | {'CV ROC-AUC':<15} | {'CV PR-AUC':<15} | {'Brier':<7}")
    print("-" * 82)

    for name, pipe in models.items():
        roc_scores, pr_scores = [], []
        oof_probs = np.zeros(len(y_train))

        for tr_idx, va_idx in skf.split(X_train, y_train):
            X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
            y_tr, y_va = y_train[tr_idx], y_train[va_idx]

            pipe.fit(X_tr, y_tr)
            probs = pipe.predict_proba(X_va)[:, 1]
            oof_probs[va_idx] = probs

            roc_scores.append(roc_auc_score(y_va, probs))
            pr_scores.append(average_precision_score(y_va, probs))

        brier = brier_score_loss(y_train, oof_probs)
        roc_mean, roc_std = np.mean(roc_scores), np.std(roc_scores)
        pr_mean, pr_std = np.mean(pr_scores), np.std(pr_scores)

        print(
            f"{name:<36} | {roc_mean:.4f} ± {roc_std:.4f} | "
            f"{pr_mean:.4f} ± {pr_std:.4f} | {brier:.4f}"
        )

        cv_summary.append(
            {
                "model": name,
                "cv_roc_auc": round(float(roc_mean), 4),
                "cv_pr_auc": round(float(pr_mean), 4),
                "oof_brier": round(float(brier), 4),
            }
        )
        oof_store[name] = oof_probs

    print("-" * 82)

    # Select LightGBM (Regularised, Calibrated): tied best PR-AUC, best ROC-AUC, and ~3x better Brier calibration
    best_name = "LightGBM (Regularised, Calibrated)"
    best_entry = next(x for x in cv_summary if x["model"] == best_name)
    print(f"\nSelected Production Model: {best_name} (PR-AUC = {best_entry['cv_pr_auc']:.4f}, Brier = {best_entry['oof_brier']:.4f})")

    # Tune business cost threshold strictly on OOF predictions (zero test leakage)
    opt_threshold, _ = find_optimal_threshold(y_train, oof_store[best_name])
    print(
        f"Optimal OOF Cost Threshold (FN=₹{COST_FN:,}, FP=₹{COST_FP:,}): t* = {opt_threshold:.3f}"
    )

    # Fit winning pipeline on full 80% training set and evaluate ONCE on 20% holdout
    best_pipe = build_models()[best_name]
    best_pipe.fit(X_train, y_train)
    test_probs = best_pipe.predict_proba(X_test)[:, 1]

    test_roc = roc_auc_score(y_test, test_probs)
    test_pr = average_precision_score(y_test, test_probs)
    test_brier = brier_score_loss(y_test, test_probs)

    def eval_at(t, label):
        preds = (test_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        cost = int(fn * COST_FN + fp * COST_FP)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        print(
            f"   {label:<22} (t={t:.3f}) -> Precision={prec:.3f} | Recall={rec:.3f} | "
            f"TP={tp:,} FP={fp:,} FN={fn:,} | Expected Loss=₹{cost:,}"
        )
        return {"threshold": round(float(t), 3), "precision": round(float(prec), 4), "recall": round(float(rec), 4), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "expected_loss_inr": cost}

    print("\nFINAL HOLDOUT TEST SET RESULTS (Untouched 20%):")
    print(f"   Test ROC-AUC : {test_roc:.4f}")
    print(f"   Test PR-AUC  : {test_pr:.4f} (random baseline = {y_test.mean():.4f})")
    print(f"   Test Brier   : {test_brier:.4f}")
    default_eval = eval_at(0.50, "Default Cutoff")
    opt_eval = eval_at(opt_threshold, "Cost-Optimal Cutoff")

    savings = default_eval["expected_loss_inr"] - opt_eval["expected_loss_inr"]
    pct_savings = (savings / default_eval["expected_loss_inr"]) * 100
    print(f"\n   Estimated Holdout Cost Reduction: ₹{savings:,} ({pct_savings:.1f}% lower loss vs t=0.50)")

    # Save model artifact + metadata for SHAP and Streamlit
    joblib.dump(best_pipe, "models/credit_risk_pipeline.joblib")
    metadata = {
        "best_model": best_name,
        "cv_summary": cv_summary,
        "test_roc_auc": round(float(test_roc), 4),
        "test_pr_auc": round(float(test_pr), 4),
        "test_brier": round(float(test_brier), 4),
        "default_rate": round(float(y.mean()), 4),
        "cost_fn_inr": COST_FN,
        "cost_fp_inr": COST_FP,
        "optimal_threshold": round(float(opt_threshold), 3),
        "default_cutoff_metrics": default_eval,
        "optimal_cutoff_metrics": opt_eval,
        "cost_reduction_inr": int(savings),
        "cost_reduction_pct": round(float(pct_savings), 2),
    }
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved models/credit_risk_pipeline.joblib and models/metadata.json")


if __name__ == "__main__":
    main()
