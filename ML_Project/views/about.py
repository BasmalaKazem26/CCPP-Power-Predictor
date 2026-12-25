import streamlit as st

from src import config, ui

ctx = ui.get_ctx()
ui.hero("About", "Methodology, assumptions and limitations.")

st.markdown(f"""
### Problem
Predict the **net hourly electrical energy output (PE, MW)** of a combined-cycle power plant from four
ambient variables: temperature (AT), exhaust vacuum (V), pressure (AP) and relative humidity (RH).

### Method
- Duplicates and non-numeric rows removed; outliers kept.
- Train / test split **{int((1 - config.TEST_SIZE) * 100)} / {int(config.TEST_SIZE * 100)}**, `random_state={config.RANDOM_STATE}`.
- Six regressors, identical to the notebook: Simple Linear (AT only), Multiple Linear, Polynomial (degree 2),
  KNN (k=5, scaled), Decision Tree (depth 10), SVR (RBF, C=100, ε=0.1, scaled).
- Metrics: R², MAE, RMSE on the held-out set. Cross-validation (5-fold) on the training set.

### Uncertainty
Prediction intervals are **empirical**: the point prediction plus the lower/upper quantiles of the model's
held-out residuals. They assume future errors resemble test-set errors and do not widen for inputs far from the data.

### Limitations
- Trained on one plant's data; do not extrapolate beyond the displayed training ranges.
- Intervals are marginal (same width everywhere), not conditional on the input.
- Correlated inputs (AT and V) make single-feature sensitivity plots indicative, not causal.
""")

st.caption(f"Dataset: {len(ctx.df):,} clean rows · {len(config.FEATURES)} features · target `{config.TARGET}`")
