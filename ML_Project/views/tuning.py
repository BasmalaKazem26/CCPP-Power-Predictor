import streamlit as st

from src import modeling, services, ui

ctx = ui.get_ctx()
art = ctx.art
ui.hero("Hyper-parameter Tuning", "Grid search with 3-fold CV on the training set; compared fairly on the test set.")

tunable = [m for m in modeling.TUNING_GRIDS]
name = st.selectbox("Model to tune", tunable, index=tunable.index("KNN Regressor"))
st.caption("Search space: " + " · ".join(f"`{k.split('__')[-1]}` ∈ {v}" for k, v in modeling.TUNING_GRIDS[name].items()))

if st.button("Run grid search", type="primary"):
    st.session_state["last_tune"] = services.tune(art, name, ctx.key)

t = st.session_state.get("last_tune")
if t and t["name"] == name:
    base = art.results.set_index("Model").loc[name] if name in art.results["Model"].values else None
    a, b, c = st.columns(3)
    a.metric("Best CV R²", f"{t['best_cv_r2']:.4f}")
    b.metric("Test R²", f"{t['test']['R2']:.4f}",
             delta=f"{t['test']['R2'] - base['R2']:+.4f}" if base is not None else None)
    c.metric("Test RMSE", f"{t['test']['RMSE']:.3f} MW",
             delta=f"{t['test']['RMSE'] - base['RMSE']:+.3f}" if base is not None else None, delta_color="inverse")
    st.success(f"Best parameters: `{ {k.split('__')[-1]: v for k, v in t['best_params'].items()} }`")

    with st.expander("All combinations"):
        tbl = t["cv_table"].copy()
        tbl["params"] = tbl["params"].astype(str)
        st.dataframe(tbl, hide_index=True, width="stretch",
                     column_config={"mean_test_score": st.column_config.NumberColumn("CV R²", format="%.4f"),
                                    "std_test_score": st.column_config.NumberColumn("Std", format="%.4f")})

    if st.button("Use tuned model across the app"):
        tuned_name = f"{name} (tuned)"
        st.session_state.setdefault("tuned", {})[tuned_name] = {"estimator": t["estimator"], "cols": t["cols"]}
        st.toast(f"Added “{tuned_name}” to Leaderboard, Predict and Batch.", icon="✅")
        st.rerun()

if st.session_state.get("tuned"):
    st.divider()
    st.caption("Tuned models in this session: " + ", ".join(f"**{k}**" for k in st.session_state["tuned"]))
    if st.button("Clear tuned models"):
        st.session_state["tuned"] = {}
        st.rerun()
