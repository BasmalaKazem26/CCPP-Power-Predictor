"""CCPP Power Output Predictor — entry point & navigation."""
import streamlit as st

from src import ui

st.set_page_config(page_title="CCPP Power Predictor", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()

nav = st.navigation(
    {
        "Analyze": [
            st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
            st.Page("views/explorer.py", title="Data Explorer", icon=":material/insights:"),
        ],
        "Model": [
            st.Page("views/models.py", title="Model Comparison", icon=":material/leaderboard:"),
            st.Page("views/tuning.py", title="Hyper-parameter Tuning", icon=":material/tune:"),
        ],
        "Use": [
            st.Page("views/predict.py", title="Predict", icon=":material/bolt:"),
            st.Page("views/batch.py", title="Batch Predict", icon=":material/upload_file:"),
        ],
        "Info": [st.Page("views/about.py", title="About", icon=":material/info:")],
    }
)

with st.sidebar:
    st.divider()
    upload = st.file_uploader("Dataset (.xlsx / .csv)", type=["xlsx", "csv"],
                              help="Required columns: AT, V, AP, RH, PE. Leave empty to use CCPP/Folds5x2_pp.xlsx")

ctx = ui.bootstrap(upload)
if ctx is None:
    st.stop()

with st.sidebar:
    st.caption("TOP MODEL (test set)")
    st.markdown(f"**{ctx.best['Model']}**")
    st.caption(f"R² {ctx.best['R2']:.4f} · RMSE {ctx.best['RMSE']:.2f} MW · {len(ctx.df):,} rows")

nav.run()
