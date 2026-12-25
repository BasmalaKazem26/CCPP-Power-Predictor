import streamlit as st

from src import charts, modeling, services, ui

ctx = ui.get_ctx()
art = ctx.art
ui.hero("Model Comparison", "Six regressors from the notebook, evaluated on a held-out 20 % test set.")

st.subheader("Leaderboard")
res = art.results.copy()
res.insert(0, "Rank", range(1, len(res) + 1))
left, right = st.columns([3, 2])
left.dataframe(
    res, hide_index=True, width="stretch",
    column_config={
        "R2": st.column_config.ProgressColumn("R²", min_value=float(res["R2"].min()) - 0.02, max_value=1.0, format="%.4f"),
        "MAE": st.column_config.NumberColumn("MAE (MW)", format="%.3f"),
        "RMSE": st.column_config.NumberColumn("RMSE (MW)", format="%.3f"),
    },
)
right.plotly_chart(charts.leaderboard(art.results), width="stretch")

with st.expander("5-fold cross-validation on the training set"):
    if st.button("Run cross-validation", type="primary"):
        st.session_state["cv_table"] = services.cv(art, ctx.key)
    if "cv_table" in st.session_state:
        st.dataframe(st.session_state["cv_table"], hide_index=True, width="stretch",
                     column_config={"Mean CV R2": st.column_config.NumberColumn(format="%.4f"),
                                    "Std CV R2": st.column_config.NumberColumn(format="%.4f")})
        st.caption("A small std means the score is stable across folds.")
    else:
        st.caption("Runs on demand — SVR makes it take a few seconds.")

st.subheader("Diagnostics")
name = st.selectbox("Model", art.names, key="diag_model")
y_te, y_pred, resid = art.y_te.to_numpy(), art.preds[name], art.resid[name]
m = art.results.set_index("Model").loc[name]
a, b, c = st.columns(3)
a.metric("R²", f"{m['R2']:.4f}"); b.metric("MAE", f"{m['MAE']:.2f} MW"); c.metric("RMSE", f"{m['RMSE']:.2f} MW")

d1, d2 = st.columns(2)
d1.plotly_chart(charts.actual_vs_pred(y_te, y_pred), width="stretch")
d2.plotly_chart(charts.residuals(y_pred, resid), width="stretch")

e1, e2 = st.columns(2)
e1.plotly_chart(charts.residual_hist(resid), width="stretch")
with e2:
    imp = services.importance(art, name, hash((ctx.key, repr(art.fitted[name][0]))))
    st.plotly_chart(charts.importance(imp), width="stretch")

if name == "Simple Linear Regression":
    st.caption("This model uses **AT only**, as in the notebook.")

st.download_button("Download model (.joblib)", modeling.export_model(art, name),
                   file_name=f"ccpp_{name.lower().replace(' ', '_')}.joblib",
                   help="Contains the fitted sklearn pipeline, feature list and test metrics.")
