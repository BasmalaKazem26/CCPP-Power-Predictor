import pandas as pd
import streamlit as st

from src import config, ui

ctx = ui.get_ctx()
df, q, best = ctx.df, ctx.quality, ctx.best
ui.hero("Combined Cycle Power Plant", "Predicting net hourly electrical output (PE) from ambient conditions.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clean samples", f"{len(df):,}")
c2.metric("Duplicates removed", f"{q.duplicates:,}")
c3.metric("Top model R²", f"{best['R2']:.4f}")
c4.metric("Top model RMSE", f"{best['RMSE']:.2f} MW")

st.info(f"**{best['Model']}** leads on the held-out 20 % test set "
        f"(R² {best['R2']:.4f} · MAE {best['MAE']:.2f} MW · RMSE {best['RMSE']:.2f} MW). "
        "Use **Predict** for a single scenario or **Batch Predict** for files.")

tab_prev, tab_q, tab_stats = st.tabs(["Preview", "Data quality", "Statistics"])

with tab_prev:
    left, right = st.columns([3, 2])
    left.dataframe(df.head(200), width="stretch", height=340,
                   column_config={c: st.column_config.NumberColumn(format="%.2f") for c in df.columns})
    right.dataframe(
        pd.DataFrame([{"Column": k, "Meaning": v["name"], "Unit": v["unit"]} for k, v in config.FEATURE_INFO.items()]
                     + [{"Column": "PE", "Meaning": config.TARGET_INFO["name"] + " (target)",
                         "Unit": config.TARGET_INFO["unit"]}]),
        hide_index=True, width="stretch")

with tab_q:
    a, b = st.columns(2)
    a.metric("Raw rows", f"{q.raw_rows:,}")
    b.metric("Rows used", f"{q.clean_rows:,}", delta=f"-{q.raw_rows - q.clean_rows:,} dropped", delta_color="off")
    qual = pd.DataFrame({
        "Missing values": pd.Series(q.missing),
        "IQR outliers": pd.Series(q.outliers),
    }).fillna(0).astype(int)
    qual["Outlier %"] = (qual["IQR outliers"] / len(df) * 100).round(2)
    st.dataframe(qual, width="stretch")
    st.caption("Outliers use the 1.5×IQR rule and are **kept** in training (they are physically plausible readings).")

with tab_stats:
    st.dataframe(df.describe().T, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in df.describe().columns})
