import json

BT = chr(96) * 3

with open("models/metadata.json") as f:
    m = json.load(f)

cv_rows = "\n".join(
    f"| {r['model']} | {r['cv_roc_auc']:.4f} | {r['cv_pr_auc']:.4f} | {r['oof_brier']:.4f} |"
    for r in m["cv_summary"]
)

def_m = m["default_cutoff_metrics"]
opt_m = m["optimal_cutoff_metrics"]

readme = f"""# Credit Default Risk Prediction with SHAP Explainability

End-to-end banking credit risk scoring pipeline predicting 2-year serious delinquency (`SeriousDlqin2yrs`) on the Kaggle **Give Me Some Credit** dataset (150,000 borrowers, 6.68% default rate), built with **leak-free `scikit-learn` preprocessing**, **calibrated LightGBM probability estimation**, **cost-sensitive threshold optimisation**, **SHAP explainability**, and an interactive **Streamlit** underwriting dashboard.

---

## Key Banking Data Findings (EDA Audit)

Before modelling, a targeted audit uncovered five real-world credit-bureau anomalies that directly shaped the preprocessing pipeline:

1. **Severe Class Imbalance (6.68% Default Rate):** 10,026 defaults out of 150,000 borrowers — making Accuracy misleading and **PR-AUC (`average_precision_score`)** the primary selection metric alongside ROC-AUC and Brier calibration.
2. **Informative Missingness:** `MonthlyIncome` is missing in 19.82% of rows and `NumberOfDependents` in 2.62%, and missing-value cohorts default at lower rates (5.61% vs. 6.95%; 4.56% vs. 6.74%), justifying explicit binary missingness indicators.
3. **High-Risk Sentinel Codes (`96` / `98`):** All three delinquency columns contain 269 bureau sentinel rows (`96`/`98`) exhibiting a **54.65% default rate** (>8x portfolio baseline). Capturing `has_delinq_sentinel` before replacing sentinels with `NaN` preserves the risk signal without distorting numerical ratios.
4. **`DebtRatio` Scale Inconsistency:** Median `DebtRatio` is `0.296` when `MonthlyIncome` is reported, but `1,159.0` when `MonthlyIncome` is missing (raw monthly debt stored when income was absent). Reconstructing `LogEstMonthlyDebt` fixes this scale mismatch cleanly.
5. **Duplicate Leakage Prevention:** Removed 609 exact duplicate records *prior* to the stratified 80/20 train-holdout split, leaving 149,391 unique borrowers.

---

## Model Benchmark (5-Fold Stratified CV)

All medians, 99th-percentile caps, scaling, and SMOTE resampling were fitted strictly inside each training fold to guarantee zero data leakage.

| Model | 5-Fold ROC-AUC | 5-Fold PR-AUC | OOF Brier Score (Lower = Better) |
|---|---:|---:|---:|
{cv_rows}

**Why `{m["best_model"]}` was selected for production:**
* Matches the highest PR-AUC and achieves the strongest ROC-AUC while delivering **~2.7x better probability calibration** (`Brier = {m["test_brier"]:.4f}`) than class-weighted LightGBM.
* Calibrated Probabilities of Default (PD) are mandatory for downstream Basel Expected Credit Loss ($ECL = PD \\times LGD \\times EAD$) and principled cost-based thresholding.
* SMOTE inside CV degraded PR-AUC, confirming that well-regularised gradient-boosted trees with threshold tuning outperform synthetic oversampling on tabular credit data.

---

## Untouched Holdout Performance & Cost-Based Thresholding

Assuming asymmetric banking loss where a missed default (`FN`) costs **₹{m["cost_fn_inr"]:,}** and rejecting a safe borrower (`FP`, foregone interest) costs **₹{m["cost_fp_inr"]:,}**, the decision cutoff was optimised strictly on out-of-fold training predictions ($t^* = {m["optimal_threshold"]:.3f}$) and evaluated once on the 20% holdout set:

* **Holdout ROC-AUC:** `{m["test_roc_auc"]:.4f}`
* **Holdout PR-AUC:** `{m["test_pr_auc"]:.4f}` (random baseline = `{m["default_rate"]:.4f}`)
* **Holdout Brier Score:** `{m["test_brier"]:.4f}`

| Policy | Threshold | Precision | Recall | TP | FP | FN | Holdout Expected Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default Cutoff | `{def_m["threshold"]:.3f}` | {def_m["precision"]:.3f} | {def_m["recall"]:.3f} | {def_m["tp"]:,} | {def_m["fp"]:,} | {def_m["fn"]:,} | ₹{def_m["expected_loss_inr"]:,} |
| **Cost-Optimal Cutoff** | **`{opt_m["threshold"]:.3f}`** | **{opt_m["precision"]:.3f}** | **{opt_m["recall"]:.3f}** | **{opt_m["tp"]:,}** | **{opt_m["fp"]:,}** | **{opt_m["fn"]:,}** | **₹{opt_m["expected_loss_inr"]:,}** |

**Estimated Holdout Loss Reduction:** **₹{m["cost_reduction_inr"]:,} ({m["cost_reduction_pct"]:.1f}% lower loss)** compared to the arbitrary `0.50` threshold.

![Model Evaluation Curves](assets/model_evaluation.png)

---

## SHAP Explainability (Regulatory & Adverse Action Audit)

TreeSHAP confirms that both raw credit behaviour and domain-engineered features drive predictions—`WeightedPastDue` (#2), `TotalPastDue` (#3), and `LogEstMonthlyDebt` (#7) rank among the top global risk predictors.

### Global Risk Drivers
![Global SHAP Summary](assets/shap_summary.png)

### Individual Borrower Explanations (Adverse Action Waterfalls)
| High-Risk Borrower (Decline) | Low-Risk Borrower (Approve) |
|---|---|
| ![High Risk Waterfall](assets/shap_waterfall_high_risk.png) | ![Low Risk Waterfall](assets/shap_waterfall_low_risk.png) |

---

## Project Structure & Quick Start

{BT}text
credit-risk-shap/
├── app.py                   # Interactive Streamlit underwriting + live SHAP dashboard
├── src/
│   ├── eda.py               # Targeted banking data anomaly audit
│   ├── preprocess.py        # Leak-free custom scikit-learn transformer
│   ├── train.py             # 5-fold CV benchmark, OOF threshold tuning & artifact export
│   └── explain.py           # ROC/PR/Calibration curves & global/local TreeSHAP plots
├── models/                  # Saved joblib pipeline and evaluation metadata.json
├── assets/                  # Generated evaluation & SHAP visualisations
└── requirements.txt
{BT}

{BT}bash
# 1. Install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Place Kaggle cs-training.csv into data/raw/ and run pipeline
python src/eda.py
python src/train.py
python src/explain.py

# 3. Launch interactive dashboard
streamlit run app.py
{BT}
"""

with open("README.md", "w") as f:
    f.write("\n".join(line[3:] if line.startswith("   ") else line for line in readme.splitlines()) + "\n")

print(f"README.md generated! Loss reduction: ₹{m['cost_reduction_inr']:,} ({m['cost_reduction_pct']:.1f}%) at t* = {m['optimal_threshold']:.3f}")
