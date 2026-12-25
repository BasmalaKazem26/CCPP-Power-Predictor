import numpy as np
import pandas as pd
import streamlit as st

from src import charts, config, modeling, ui

ctx = ui.get_ctx()
df, art = ctx.df, ctx.art
ui.hero("Predict", "Estimate net power output for a set of ambient conditions, with an uncertainty band.")

F = config.FEATURES
lo = {f: float(df[f].min()) for f in F}
hi = {f: float(df[f].max()) for f in F}
step = {f: max(round((hi[f] - lo[f]) / 200, 3), 0.001) for f in F}


def snap(f: str, v: float) -> float:
    v = min(max(v, lo[f]), hi[f])
    return round(lo[f] + round((v - lo[f]) / step[f]) * step[f], 3)


def set_preset(kind: str) -> None:
    if kind == "typical":
        vals = df[F].median()
    elif kind == "hot":
        vals = df[df["AT"] >= df["AT"].quantile(0.9)][F].mean()
    else:
        vals = df[df["AT"] <= df["AT"].quantile(0.1)][F].mean()
    for f in F:
        st.session_state[f"in_{f}"] = snap(f, float(vals[f]))


for f in F:
    st.session_state.setdefault(f"in_{f}", snap(f, float(df[f].median())))

# ---- controls ---------------------------------------------------------------
with st.container(border=True):
    top = st.columns([2, 1, 1, 1, 1])
    model = top[0].selectbox("Model", art.names, index=0)
    level = top[1].select_slider("Interval", [0.8, 0.9, 0.95], value=0.9, format_func=lambda v: f"{int(v*100)} %")
    top[2].button("Typical day", on_click=set_preset, args=("typical",), width="stretch")
    top[3].button("Hot day", on_click=set_preset, args=("hot",), width="stretch")
    top[4].button("Cold day", on_click=set_preset, args=("cold",), width="stretch")

    cols = st.columns(4)
    vals = {f: c.slider(config.label(f), lo[f], hi[f], step=step[f], key=f"in_{f}") for f, c in zip(F, cols)}

x = pd.DataFrame([vals])
res = modeling.predict_interval(art, model, x, level).iloc[0]
pe = df["PE"]
pct = float((pe < res["PE_predicted"]).mean() * 100)
rmse = float(art.results.set_index("Model").loc[model, "RMSE"])

# ---- result -----------------------------------------------------------------
r1, r2 = st.columns([1, 1.6])
with r1:
    st.markdown(
        f'<div class="result"><div class="l">Predicted power output</div>'
        f'<div class="v">{res["PE_predicted"]:,.1f} MW</div>'
        f'<div class="r">{int(level*100)} % interval: {res["PE_lower"]:,.1f} – {res["PE_upper"]:,.1f} MW</div>'
        f'<div class="l">Higher than {pct:.0f} % of historical hours · model RMSE {rmse:.2f} MW</div></div>',
        unsafe_allow_html=True)
    out = [f for f in F if not lo[f] <= vals[f] <= hi[f]]
    if out:
        st.warning(f"Outside training range: {', '.join(out)}")
    if st.button("Log this scenario", width="stretch", icon=":material/playlist_add:"):
        st.session_state["history"].append({**vals, "Model": model, "PE_predicted": round(res["PE_predicted"], 2),
                                            "PE_lower": round(res["PE_lower"], 2), "PE_upper": round(res["PE_upper"], 2)})
        st.toast("Scenario logged", icon="✅")
with r2:
    st.plotly_chart(charts.gauge(res["PE_predicted"], float(pe.min()), float(pe.max()),
                                 float(pe.quantile(.33)), float(pe.quantile(.66))), width="stretch")

# ---- analysis tabs ----------------------------------------------------------
t1, t2, t3, t4 = st.tabs(["Compare models", "Sensitivity", "Response surface", "Scenario log"])

with t1:
    comp = pd.DataFrame({"Model": art.names, "Prediction": [float(modeling.predict(art, m, x)[0]) for m in art.names]})
    st.plotly_chart(charts.model_compare(comp, res["PE_lower"], res["PE_upper"]), width="stretch")
    spread = comp["Prediction"].max() - comp["Prediction"].min()
    st.caption(f"Models disagree by {spread:.1f} MW on this input. Shaded band = selected model's {int(level*100)} % interval.")

with t2:
    sweep = st.selectbox("Vary", F, format_func=config.label)
    grid = np.linspace(lo[sweep], hi[sweep], 80)
    Xs = pd.concat([x] * len(grid), ignore_index=True)
    Xs[sweep] = grid
    s = modeling.predict_interval(art, model, Xs, level)
    st.plotly_chart(charts.sweep(grid, s["PE_predicted"].to_numpy(), s["PE_lower"].to_numpy(),
                                 s["PE_upper"].to_numpy(), sweep, vals[sweep]), width="stretch")
    st.caption("Other inputs held at the values above.")

with t3:
    c1, c2 = st.columns(2)
    xc = c1.selectbox("X axis", F, index=0, format_func=config.label)
    yc = c2.selectbox("Y axis", [f for f in F if f != xc], index=0, format_func=config.label)
    gx, gy = np.linspace(lo[xc], hi[xc], 40), np.linspace(lo[yc], hi[yc], 40)
    mesh = pd.concat([x] * (40 * 40), ignore_index=True)
    XX, YY = np.meshgrid(gx, gy)
    mesh[xc], mesh[yc] = XX.ravel(), YY.ravel()
    z = modeling.predict(art, model, mesh).reshape(40, 40)
    st.plotly_chart(charts.surface(gx, gy, z, xc, yc, (vals[xc], vals[yc])), width="stretch")

with t4:
    hist = st.session_state.get("history", [])
    if hist:
        h = pd.DataFrame(hist)
        st.dataframe(h, width="stretch", hide_index=True)
        a, b = st.columns(2)
        a.download_button("Download log (CSV)", h.to_csv(index=False).encode(), "ccpp_scenarios.csv", "text/csv")
        if b.button("Clear log"):
            st.session_state["history"] = []
            st.rerun()
    else:
        st.caption("No scenarios logged yet — use “Log this scenario”.")
