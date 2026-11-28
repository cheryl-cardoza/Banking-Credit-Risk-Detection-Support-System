# Banking Credit Decision Support System (CDSS)
### Practicals 9 & 10 Integration

AI-assisted credit risk analysis and loan decision support application integrating **XGBoost**, **Deep Neural Network (DNN)**, and a **Combined Ensemble Model** with full **Explainable AI (XAI)**, **Model Evaluation**, and **Responsible AI** governance.

---

## Key Features

1. **Multi-Model Applicant Assessment**:
   - Single input form accepting all 11 core credit attributes.
   - Dual-branch preprocessing:
     - 26 features for TensorFlow DNN (`dnn_preprocessor.pkl`).
     - 42 domain-engineered features (`income_to_loan`, `high_loan_burden`, `age_group`, etc.) for XGBoost (`credit_risk_best_model.pkl`).
   - Simultaneous risk score predictions across **XGBoost**, **DNN**, and **Combined Soft-Voting Ensemble**.

2. **Documented Lending Decision Support Policy**:
   - Defensible policy thresholds:
     - **Approved (Low Risk Tier)**: Combined Risk < 20%
     - **Further Review Required (Moderate Risk Tier)**: 20% ≤ Combined Risk ≤ 45%
     - **Rejected (High Risk Tier)**: Combined Risk > 45%
   - Distinguishes default risk probability from approval decisions, maintaining human-in-the-loop oversight.

3. **Explainable AI (XAI) Suite**:
   - **SHAP (TreeExplainer)**: Visualizes feature contributions pushing predictions away from the baseline log-odds.
   - **LIME (Local Interpretable Model-agnostic Explanations)**: Local linear surrogate models around the applicant's input space.
   - **Actionable Counterfactual Analysis**: Interactive sliders demonstrating feasible changes (e.g. loan amount, income) to cross decision boundaries.

4. **Rigorous Model Evaluation**:
   - Benchmark evaluation on actual 20% stratified test set (6,517 samples):
     - **XGBoost**: Accuracy: 94.03% | ROC-AUC: 0.9652 | F1: 0.8431 | Latency: ~0.08 ms
     - **DNN**: Accuracy: 92.37% | ROC-AUC: 0.9201 | F1: 0.7961 | Latency: ~0.14 ms
     - **Combined Ensemble**: Accuracy: 93.45% | ROC-AUC: 0.9545 | F1: 0.8261
   - Interactive ROC Curves and Confusion Matrices.

5. **Prediction Uncertainty & Responsible AI**:
   - Epistemic inter-model disagreement & Shannon entropy metrics.
   - Comprehensive Responsible AI framework covering Demographic Parity, Fair Credit Reporting Act (FCRA), GDPR Art. 22 compliance, and HITL governance.

6. **Downloadable Assessment Reports**:
   - JSON report export for single applicants.
   - Batch CSV export with multi-model scores and decision tiers.

---

## Setup & Running Instructions

### 1. Requirements & Dependencies
Ensure your environment has the required packages installed:
```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Launch the Streamlit Application
Run via Streamlit:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
or launch using the direct python wrapper (with auto `.venv` detection):
```powershell
python app.py
```
Open `http://localhost:8501` in your browser.

### 3. Verify Artifacts & Model Compatibility
To run cross-checks and inspect saved models:
```powershell
python inspect_artifacts.py
```
