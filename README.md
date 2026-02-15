# Early Health Risk Detection

**AI/ML prototype for the Hea Hackathon** — Detecting weak, early health risk signals from self-reported longitudinal data. Context-aware anomaly detection, risk scoring with categories, and safe follow-up questions. No diagnosis, no treatment — built for real-world pilot readiness.

---

## What We Built

A full pipeline that:

1. **Ingests** real-world survey data (HRS RAND): Waves 12–14 as inputs, Wave 15 as the outcome horizon.
2. **Engineers kinetic signals** — velocity, acceleration, volatility — so risk is measured *vs. the person’s own baseline*, not raw levels.
3. **Trains** a calibrated XGBoost “Sentinel” model with **Custom Focal Loss** and F₂-optimized threshold (recall-weighted for screening).
4. **Scores** each person with a risk probability, a **risk category** (Metabolic, Psycho-Emotional, Sleep), and **primary drivers**.
5. **Outputs** a safe, empathetic follow-up question (context-aware, non-diagnostic) and full **explainability** (SHAP + driver report).

All code is open source and reproducible.

---

## Technical Overview

### Data & Anti-Leakage

- **Source:** [HRS RAND](https://hrs.isr.umich.edu/data-products/rand) (`randhrs1992_2022v1.dta`) — self-reported, longitudinal.
- **Inputs:** Waves 12–14 (2014–2018). **Target:** Wave 15 (2020) CESD ≥ 3.
- **Zero Leakage:** Future columns (`R15...`) and medical history (`med`, `doc`, `hosp`, `rx`, `treat`, `psych`, `depre`) are strictly dropped. The model predicts solely based on *past trajectory*. Scalers are fit on the training set only.

### Context-Aware Baseline

- We restrict to a **healthy baseline** cohort: CESD &lt; 3 in all three input waves. We then predict who *transitions* to at-risk in Wave 15.
- Risk is thus relative to the person’s own prior state — early, weak signals of change rather than cross-sectional snapshots.

### Kinetic Feature Engineering (The "Physics of Aging")

We do not use raw snapshots. We engineer the *dynamics* of health. For each domain with full R12–R13–R14 history we compute:

| Signal       | Formula / meaning |
|-------------|-------------------|
| **Velocity** | Change over 4 years (e.g. R14 − R12). The trend. |
| **Acceleration** | Change in the rate of change (recent 2-year Δ minus previous 2-year Δ). "Is the decline speeding up?" |
| **Volatility** | Standard deviation across the three waves. Instability as a risk signal. |

Raw R12/R13/R14 values are not fed to the model; only these dynamics are. That keeps the model focused on *trajectory*, not level.

### Model Architecture

- **Engine:** **XGBoost with Custom Focal Loss**. We use a **custom Focal Loss objective** (not standard class weighting) to solve the extreme class imbalance (~10:1). This down-weights easy negatives and forces the gradient to focus on hard-to-classify "at-risk" signals — superior to `scale_pos_weight` alone.
- **Calibration:** A **manual Isotonic Regression** layer (on a held-out 20% calibration set) ensures risk scores are mathematically accurate probabilities (e.g. "75% risk" reflects true positive rate in calibration).
- **Threshold:** Chosen on the calibration set to **maximize F₂-score** (β = 2: recall weighted twice as precision), so we favor not missing at-risk individuals.
- **Final model:** **Hybrid Sentinel** — kinetic features + Wave-14 static context (BMI, CESD, sleep, activity, etc.). Trained on 60% train, calibrated on 20%, evaluated on a strictly locked 20% test set. Splits are stratified; no information from test or calibration is used in training or scaling.

### Evaluation & Fairness

Reported on the **strictly locked** 20% test set (**zero leakage**):

- **Recall (Sensitivity):** The primary safety metric — catching the at-risk individual. The system acts as a "Health Smoke Detector": highly sensitive so no at-risk person is ignored.
- **Precision:** Intentionally traded off to minimize false negatives (screening vs. diagnostic philosophy).
- **F₂-score** — primary competition metric (recall-focused).
- **ROC-AUC** — discriminative performance vs. benchmarks.
- **PR-AUC** — performance under class imbalance.

Confusion matrix and **fairness audit** (F₂ by gender) are computed and displayed in the notebook to ensure equal protection across groups.

### Results (Visual)

*Velocity of BMI and Sleep Volatility are among the top drivers of risk.*

![SHAP: Top drivers of risk](img/shap_summary_plot.png)

*The Sentinel Safety Net: High Recall ensures minimal missed cases.*

![Confusion matrix / Sentinel safety](img/conf_matrix.png)

### Explainability & Risk Report

- **SHAP:** TreeExplainer on the final model; beeswarm/summary plot of sentinel drivers.
- **Per-person report** (`generate_health_report(patient_id, ...)`):
  - **Status:** At Risk / Stable  
  - **Risk score:** Calibrated probability (e.g. 0.32 → “32%”)  
  - **Category:** Metabolic Risk | Psycho-Emotional Risk | Sleep Hygiene Risk (derived from which drivers fire)  
  - **Primary drivers:** e.g. “High Depressive Symptoms”, “Chronic Sleep Issues”, “Metabolic Fluctuations”, “Decreasing Physical Activity”  
  - **Follow-up question:** Empathetic, context-aware, non-diagnostic (e.g. “Have you been finding it hard to stay asleep?”).

Ethics: wording is strictly “at risk” / “drivers” / “follow-up”; no diagnosis or treatment suggestion.

---

## Reproducibility

### Setup

```bash
git clone https://github.com/abdelaalimouid/kinetic-sentinel.git
cd rhs_dataset
pip install -r requirements.txt
```

### Data

Place the HRS RAND Stata file at the path used in the notebook (e.g. set `DATA_PATH` in the first cell to your local path or Kaggle mount).

### Run

Open `rhs.ipynb` and run all cells in order. The pipeline will:

1. Load and lock the cohort  
2. Engineer kinetic features  
3. Split train / calibration / test and scale  
4. Train and calibrate the Sentinel model  
5. Optimize the F₂ threshold  
6. (Optional) SMOTE + feature pruning variant  
7. Train the **final Hybrid Sentinel** and optimize its threshold  
8. **Final audit** on the test set (F₂, ROC-AUC, PR-AUC, confusion matrix, fairness)  
9. SHAP summary and a demo health report for a high-risk patient  

Exact metric values are printed in the notebook when you run it.

---

## Project Structure

```
rhs_dataset/
├── README.md           # This file
├── requirements.txt    # Python dependencies
├── rhs.ipynb           # Full pipeline (data → model → audit → report)
└── docs/               # Optional: add shap_drivers.png, sentinel_safety.png for README figures
```

---

## Hackathon Alignment

| Requirement | How we address it |
|-------------|-------------------|
| **Context-aware anomaly detection** | Healthy-baseline cohort + kinetic (velocity/acceleration/volatility) features — risk vs. own baseline. |
| **Risk scoring + risk category** | Calibrated probability + Metabolic / Psycho-Emotional / Sleep category from driver logic. |
| **Safe, empathetic follow-up** | Context-aware question per category; no diagnosis or treatment language. |
| **No diagnosis / no prescribing** | Strict wording: “at risk”, “drivers”, “follow-up” only. |
| **No data leakage** | Inputs R12–R14 only; exclusions for med/rx/psych; scaler fit on train only. |
| **Real-world usability** | Self-reported HRS data; robust scaling; interpretable drivers and report. |
| **Cost efficiency** | Single XGBoost model, no external APIs; runs on CPU. |
| **Open source** | 100% open stack (pandas, sklearn, XGBoost, SHAP, imbalanced-learn). |
| **Explainability** | SHAP + per-person driver list and risk category. |
| **Fairness** | F₂ by gender reported on the test set. |

---

## License & Data

Code in this repo is open source. HRS RAND data is subject to the [HRS data use terms](https://hrs.isr.umich.edu/data-products); ensure you have access and use it in compliance with their policy.
