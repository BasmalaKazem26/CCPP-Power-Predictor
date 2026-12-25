import io

import pandas as pd
import streamlit as st

from src import config, data, modeling, ui

ctx = ui.get_ctx()
df, art = ctx.df, ctx.art
F = config.FEATURES
ui.hero("Batch Predict", "Upload a file of conditions and get predictions with intervals for every row.")

c1, c2, c3 = st.columns([2, 1, 1])
model = c1.selectbox("Model", art.names, key="batch_model")
level = c2.select_slider("Interval", [0.8, 0.9, 0.95], value=0.9, format_func=lambda v: f"{int(v*100)} %")
c3.download_button("Template (CSV)", df[F].head(5).to_csv(index=False).encode(), "ccpp_template.csv", "text/csv",
                   width="stretch", help="Example file with the required columns")

file = st.file_uploader(f"File with columns {', '.join(F)}", type=["csv", "xlsx"], key="batch_file")
if file:
    try:
        raw = data.read_table(file)
        missing = [c for c in F if c not in raw.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
            st.stop()
        X = raw[F].apply(pd.to_numeric, errors="coerce")
        bad = X.isna().any(axis=1)
        ok = X[~bad]
        if ok.empty:
            st.error("No valid rows to predict.")
            st.stop()

        out = raw.loc[ok.index].copy()
        out = pd.concat([out, modeling.predict_interval(art, model, ok, level).set_index(ok.index).round(2)], axis=1)
        out["in_training_range"] = ((ok >= df[F].min()) & (ok <= df[F].max())).all(axis=1)

        m = st.columns(4)
        m[0].metric("Rows predicted", f"{len(out):,}")
        m[1].metric("Rows skipped (invalid)", f"{int(bad.sum()):,}")
        m[2].metric("Mean PE", f"{out['PE_predicted'].mean():.1f} MW")
        m[3].metric("Outside training range", f"{int((~out['in_training_range']).sum()):,}")

        st.dataframe(out, width="stretch", height=340)

        xl = io.BytesIO()
        out.to_excel(xl, index=False)
        d1, d2 = st.columns(2)
        d1.download_button("Download CSV", out.to_csv(index=False).encode(), "ccpp_predictions.csv", "text/csv",
                           width="stretch")
        d2.download_button("Download Excel", xl.getvalue(), "ccpp_predictions.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    except data.DataError as exc:
        st.error(str(exc))
