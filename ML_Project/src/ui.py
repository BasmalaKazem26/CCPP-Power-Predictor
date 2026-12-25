"""Shared UI helpers: styling, page header, app context."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from . import config, data, modeling, services

CSS = """
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px;}
  header[data-testid="stHeader"] {background: transparent;}
  div[data-testid="stMetric"] {
      background:#131C2E; border:1px solid #243047; border-radius:14px; padding:14px 18px;
      box-shadow:0 1px 2px rgba(0,0,0,.35);
  }
  div[data-testid="stMetricLabel"] p {color:#94A3B8; font-size:.82rem; text-transform:uppercase; letter-spacing:.04em;}
  div[data-testid="stMetricValue"] {color:#F1F5F9;}
  .hero {background:linear-gradient(120deg,#0F766E 0%,#115E59 45%,#0B1F2E 100%); color:#fff;
         border:1px solid #1E3A44; padding:24px 30px; border-radius:18px; margin-bottom:1.1rem;}
  .hero h1 {margin:0; font-size:1.75rem; color:#fff; letter-spacing:-.01em;}
  .hero p {margin:.35rem 0 0; opacity:.85; font-size:.98rem;}
  .result {background:linear-gradient(135deg,#0F2A2E,#10232E); border:1px solid #14B8A6;
           border-radius:18px; padding:22px 26px; text-align:center;
           box-shadow:0 0 0 1px rgba(45,212,191,.08), 0 8px 30px rgba(20,184,166,.10);}
  .result .v {font-size:3rem; font-weight:700; color:#5EEAD4; line-height:1.05;}
  .result .l {color:#94A3B8; font-size:.88rem;}
  .result .r {color:#E2E8F0; font-weight:600; margin-top:.3rem;}
  .pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem; font-weight:600;
         background:#134E4A; color:#99F6E4; margin-right:6px;}
  .pill.warn {background:#451A03; color:#FCD34D;}
  footer {visibility:hidden;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


@dataclass
class Ctx:
    df: pd.DataFrame
    quality: data.Quality
    art: modeling.Artifacts
    key: int

    @property
    def best(self) -> pd.Series:
        return self.art.best


def bootstrap(upload=None) -> Ctx | None:
    """Load data, train models and publish the context into session_state."""
    try:
        df, quality = services.load(
            config.DEFAULT_DATA_PATH,
            upload.getvalue() if upload else None,
            upload.name if upload else None,
        )
    except FileNotFoundError:
        hero("⚡ CCPP Power Predictor", "Upload the dataset to get started.")
        st.info(f"`{config.DEFAULT_DATA_PATH}` not found. Place `Folds5x2_pp.xlsx` in a `CCPP/` folder "
                "next to `app.py`, or upload it from the sidebar.")
        return None
    except data.DataError as exc:
        st.error(str(exc))
        return None

    key = int(pd.util.hash_pandas_object(df, index=False).sum() % (2**31))
    if st.session_state.get("_key") != key:
        st.session_state.update(_key=key, tuned={}, history=[])
    base = services.train(df)
    st.session_state["_ctx"] = Ctx(df, quality, base, key)
    return st.session_state["_ctx"]


def get_ctx() -> Ctx:
    """Context for a page. Adds any models tuned in this session on top of the cached base models."""
    ctx = st.session_state.get("_ctx") or bootstrap()
    if ctx is None:
        st.stop()
    art = ctx.art
    for name, t in st.session_state.get("tuned", {}).items():
        art = modeling.add_model(art, name, t["estimator"], t["cols"])
    return Ctx(ctx.df, ctx.quality, art, ctx.key)
