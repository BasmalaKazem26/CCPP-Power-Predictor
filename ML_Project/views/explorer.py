import streamlit as st

from src import charts, config, ui

ctx = ui.get_ctx()
df = ctx.df
ui.hero("Data Explorer", "Distributions, correlations and how each condition drives power output.")

t1, t2, t3, t4 = st.tabs(["Distributions", "Correlations", "Feature vs PE", "Scatter matrix"])

with t1:
    col = st.selectbox("Column", config.FEATURES + ["PE"], format_func=config.label)
    st.plotly_chart(charts.histogram(df, col), width="stretch")
    s = df[col].describe()
    a, b, c, d = st.columns(4)
    a.metric("Mean", f"{s['mean']:.2f}"); b.metric("Std", f"{s['std']:.2f}")
    c.metric("Min", f"{s['min']:.2f}"); d.metric("Max", f"{s['max']:.2f}")

with t2:
    st.plotly_chart(charts.correlation(df), width="stretch")
    corr = df.corr()["PE"].drop("PE")
    top = corr.abs().idxmax()
    st.caption(f"Strongest linear link with PE: **{top}** (r = {corr[top]:.2f}). "
               "AT and V are strongly correlated with each other, so linear models share that signal.")

with t3:
    c1, c2 = st.columns(2)
    x = c1.selectbox("X axis", config.FEATURES, format_func=config.label)
    color = c2.selectbox("Colour by", [None] + [f for f in config.FEATURES if f != x],
                         format_func=lambda v: "None" if v is None else config.label(v))
    st.plotly_chart(charts.relationship(df, x, color), width="stretch")
    st.caption("Random sample of up to 3,000 points.")

with t4:
    st.plotly_chart(charts.scatter_matrix(df), width="stretch")
