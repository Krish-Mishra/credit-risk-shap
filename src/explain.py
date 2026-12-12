import json
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from preprocess import RAW_FEATURES

DATA_PATH = "data/raw/cs-training.csv"
TARGET = "SeriousDlqin2yrs"
RANDOM_STATE = 42


def main():
    pipe = joblib.load("models/credit_risk_pipeline.joblib")
    with open("models/metadata.json") as f:
        meta = json.load(f)

    df = pd.read_csv(DATA_PATH)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df = df.drop_duplicates().reset_index(drop=True)

    X = df[RAW_FEATURES]
    y = df[TARGET].values

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    test_probs = pipe.predict_proba(X_test)[:, 1]
    opt_t = meta["optimal_threshold"]

    # ------------------------------------------------------------------
    # 1. Model Evaluation Panel: ROC + PR + Calibration Curves
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    roc_auc = roc_auc_score(y_test, test_probs)
    axes[0].plot(fpr, tpr, lw=2, color="#1f77b4", label=f"LightGBM (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random (0.50)")
    axes[0].set_title("ROC Curve (Holdout)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    # Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_test, test_probs)
    pr_auc = average_precision_score(y_test, test_probs)
    base_rate = y_test.mean()
    axes[1].plot(rec, prec, lw=2, color="#d62728", label=f"LightGBM (PR-AUC = {pr_auc:.4f})")
    axes[1].axhline(base_rate, color="k", ls="--", lw=1, alpha=0.6, label=f"Baseline ({base_rate:.4f})")
    axes[1].set_title("Precision-Recall Curve (Holdout)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    # Calibration Curve
    prob_true, prob_pred = calibration_curve(y_test, test_probs, n_bins=10, strategy="quantile")
    axes[2].plot(prob_pred, prob_true, marker="o", lw=2, color="#2ca02c", label=f"Brier = {meta['test_brier']:.4f}")
    axes[2].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Perfect Calibration")
    axes[2].set_title("Probability Calibration (PD Reliability)")
    axes[2].set_xlabel("Mean Predicted PD")
    axes[2].set_ylabel("Observed Default Rate")
    axes[2].legend(loc="upper left")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("assets/model_evaluation.png", dpi=180, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # 2. SHAP Global Summary + Individual Borrower Waterfalls
    # ------------------------------------------------------------------
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    # Sample 3,000 holdout borrowers for fast, accurate global SHAP beeswarm
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X_test), size=min(3000, len(X_test)), replace=False)
    X_sample_trans = prep.transform(X_test.iloc[sample_idx])
    sample_probs = test_probs[sample_idx]

    explainer = shap.TreeExplainer(clf)
    shap_exp = explainer(X_sample_trans)
    if shap_exp.values.ndim == 3:
        shap_exp = shap_exp[:, :, 1]

    # Global Beeswarm Summary
    plt.figure(figsize=(10, 6.5))
    shap.plots.beeswarm(shap_exp, max_display=12, show=False)
    plt.title("Global Credit Default Risk Drivers (SHAP Values — Log-Odds Impact)", fontsize=12)
    plt.tight_layout()
    plt.savefig("assets/shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Pick one representative High-Risk borrower (~95th pct PD) and one Low-Risk borrower (~15th pct PD)
    order = np.argsort(sample_probs)
    low_pos = order[int(0.15 * len(order))]
    high_pos = order[int(0.95 * len(order))]

    # High-Risk Waterfall
    plt.figure(figsize=(9.5, 5.5))
    shap.plots.waterfall(shap_exp[high_pos], max_display=10, show=False)
    plt.title(
        f"High-Risk Borrower Explanation | Predicted PD = {sample_probs[high_pos]:.1%} (Cutoff = {opt_t:.1%})",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig("assets/shap_waterfall_high_risk.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Low-Risk Waterfall
    plt.figure(figsize=(9.5, 5.5))
    shap.plots.waterfall(shap_exp[low_pos], max_display=10, show=False)
    plt.title(
        f"Low-Risk Borrower Explanation | Predicted PD = {sample_probs[low_pos]:.1%} (Cutoff = {opt_t:.1%})",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig("assets/shap_waterfall_low_risk.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Print Top 8 Mean |SHAP| features for README & interview talking points
    mean_abs = np.abs(shap_exp.values).mean(axis=0)
    top_feats = pd.Series(mean_abs, index=X_sample_trans.columns).sort_values(ascending=False)
    print("\nTop 8 Global SHAP Features (Mean |SHAP| in log-odds):")
    for feat, val in top_feats.head(8).items():
        print(f"   {feat:<38} : {val:.4f}")

    print("\nSaved 4 charts to assets/:")
    print(" - assets/model_evaluation.png")
    print(" - assets/shap_summary.png")
    print(" - assets/shap_waterfall_high_risk.png")
    print(" - assets/shap_waterfall_low_risk.png")


if __name__ == "__main__":
    main()
