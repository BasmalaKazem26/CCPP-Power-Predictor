"""Streamlit caching wrappers around the pure data / modeling layers."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from . import data, modeling


@st.cache_data(show_spinner="Loading data…")
def load(path: str, upload_bytes: bytes | None, upload_name: str | None) -> tuple[pd.DataFrame, data.Quality]:
    if upload_bytes is not None:
        buf = io.BytesIO(upload_bytes)
        raw = data.read_table(buf, upload_name)
    else:
        raw = data.read_table(Path(path))
    return data.clean(raw)


@st.cache_resource(show_spinner="Training 6 models…")
def train(df: pd.DataFrame) -> modeling.Artifacts:
    return modeling.train_all(df)


@st.cache_data(show_spinner="Running 5-fold cross-validation…")
def cv(_art: modeling.Artifacts, key: int) -> pd.DataFrame:
    return modeling.cross_validate(_art)


@st.cache_data(show_spinner="Computing permutation importance…")
def importance(_art: modeling.Artifacts, name: str, key: int) -> pd.DataFrame:
    return modeling.feature_importance(_art, name)


@st.cache_resource(show_spinner="Searching hyper-parameters…")
def tune(_art: modeling.Artifacts, name: str, key: int) -> dict:
    return modeling.tune(_art, name)
