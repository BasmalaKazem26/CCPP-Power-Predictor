"""Plotly figure factories — consistent style, no Streamlit dependency."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import AMBER, FEATURES, RED, SLATE, TEAL, TEAL_LIGHT, label


def style(fig: go.Figure, height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=50, b=10),
        font=dict(family="Inter, system-ui, sans-serif", size=13, color="#E2E8F0"),
        title=dict(font=dict(size=15), x=0.0),
        showlegend=legend, legend=dict(orientation="h", y=1.1, x=0),
        hoverlabel=dict(bgcolor="#1E293B", font_color="#F1F5F9"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#1E293B", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#1E293B", zeroline=False)
    return fig


def histogram(df: pd.DataFrame, col: str) -> go.Figure:
    fig = px.histogram(df, x=col, nbins=40, marginal="box", color_discrete_sequence=[TEAL])
    fig.update_layout(xaxis_title=label(col), yaxis_title="Count")
    return style(fig, 440, legend=False)


def correlation(df: pd.DataFrame) -> go.Figure:
    fig = px.imshow(df.corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    return style(fig, 460, legend=False)


def relationship(df: pd.DataFrame, x: str, color: str | None = None) -> go.Figure:
    sample = df.sample(min(len(df), 3000), random_state=1)
    fig = px.scatter(sample, x=x, y="PE", color=color, opacity=0.5,
                     color_continuous_scale="Tealgrn" if color else None,
                     color_discrete_sequence=[TEAL], labels={x: label(x), "PE": label("PE")})
    return style(fig, 450, legend=False)


def scatter_matrix(df: pd.DataFrame) -> go.Figure:
    sample = df.sample(min(len(df), 1500), random_state=1)
    fig = px.scatter_matrix(sample, dimensions=FEATURES + ["PE"], opacity=0.35, color_discrete_sequence=[TEAL])
    fig.update_traces(diagonal_visible=False, marker=dict(size=3))
    return style(fig, 640, legend=False)


def leaderboard(results: pd.DataFrame) -> go.Figure:
    d = results.sort_values("R2")
    fig = go.Figure(go.Bar(
        x=d["R2"], y=d["Model"], orientation="h", marker_color=TEAL,
        text=d["R2"].map("{:.4f}".format), textposition="outside", cliponaxis=False,
    ))
    fig.update_xaxes(range=[max(0, d["R2"].min() - 0.05), min(1.0, d["R2"].max() + 0.02)], title="R² (test set)")
    return style(fig, 340, legend=False)


def actual_vs_pred(y_true, y_pred) -> go.Figure:
    lo, hi = float(np.min(y_true)), float(np.max(y_true))
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=y_true, y=y_pred, mode="markers", marker=dict(color=TEAL, opacity=0.4, size=5),
                               name="Samples"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=RED, dash="dash"), name="Ideal"))
    fig.update_layout(title="Actual vs Predicted", xaxis_title="Actual PE (MW)", yaxis_title="Predicted PE (MW)")
    return style(fig)


def residuals(y_pred, resid) -> go.Figure:
    fig = go.Figure(go.Scattergl(x=y_pred, y=resid, mode="markers",
                                 marker=dict(color=SLATE, opacity=0.4, size=5)))
    fig.add_hline(y=0, line_dash="dash", line_color=RED)
    fig.update_layout(title="Residuals vs Predicted", xaxis_title="Predicted PE (MW)", yaxis_title="Residual (MW)")
    return style(fig, legend=False)


def residual_hist(resid) -> go.Figure:
    fig = px.histogram(x=resid, nbins=40, color_discrete_sequence=[SLATE])
    fig.add_vline(x=0, line_dash="dash", line_color=RED)
    fig.update_layout(title="Residual distribution", xaxis_title="Residual (MW)", yaxis_title="Count")
    return style(fig, legend=False)


def importance(imp: pd.DataFrame) -> go.Figure:
    d = imp.sort_values("Importance")
    fig = go.Figure(go.Bar(x=d["Importance"], y=d["Feature"], orientation="h", marker_color=TEAL,
                           error_x=dict(type="data", array=d["Std"], color=SLATE)))
    fig.update_layout(title="Permutation importance (drop in test R²)", xaxis_title="Δ R²")
    return style(fig, 320, legend=False)


def gauge(value: float, lo: float, hi: float, q33: float, q66: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": " MW", "valueformat": ".1f"},
        gauge={"axis": {"range": [lo, hi]}, "bar": {"color": TEAL},
               "steps": [{"range": [lo, q33], "color": "#1E293B"},
                         {"range": [q33, q66], "color": "#334155"},
                         {"range": [q66, hi], "color": "#475569"}]},
    ))
    return style(fig, 230, legend=False)


def model_compare(preds: pd.DataFrame, lo: float | None = None, hi: float | None = None) -> go.Figure:
    d = preds.sort_values("Prediction")
    fig = go.Figure(go.Bar(x=d["Prediction"], y=d["Model"], orientation="h", marker_color=TEAL,
                           text=d["Prediction"].map("{:.1f}".format), textposition="outside", cliponaxis=False))
    if lo is not None and hi is not None:
        fig.add_vrect(x0=lo, x1=hi, fillcolor=AMBER, opacity=0.12, line_width=0)
    fig.update_xaxes(range=[d["Prediction"].min() - 15, d["Prediction"].max() + 8], title="Predicted PE (MW)")
    return style(fig, 330, legend=False)


def sweep(x: np.ndarray, y: np.ndarray, lo: np.ndarray, hi: np.ndarray, col: str, current: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[hi, lo[::-1]], fill="toself",
                             fillcolor="rgba(45,212,191,.16)", line=dict(width=0), name="Interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=TEAL, width=3), name="Prediction"))
    fig.add_vline(x=current, line_dash="dot", line_color=AMBER)
    fig.update_layout(xaxis_title=label(col), yaxis_title="Predicted PE (MW)")
    return style(fig, 360)


def surface(gx: np.ndarray, gy: np.ndarray, z: np.ndarray, xc: str, yc: str, point: tuple[float, float]) -> go.Figure:
    fig = go.Figure(go.Contour(x=gx, y=gy, z=z, colorscale="Tealgrn", contours=dict(showlabels=True),
                               colorbar=dict(title="PE (MW)")))
    fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers",
                             marker=dict(color=AMBER, size=13, line=dict(color="#0B1220", width=2)), name="Current"))
    fig.update_layout(xaxis_title=label(xc), yaxis_title=label(yc))
    return style(fig, 460, legend=False)
