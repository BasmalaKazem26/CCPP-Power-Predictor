"""Data loading, validation and quality report (no Streamlit dependency)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from .config import FEATURES, TARGET


class DataError(ValueError):
    """Raised when the dataset is unusable."""


@dataclass
class Quality:
    raw_rows: int = 0
    dropped_missing: int = 0
    duplicates: int = 0
    missing: dict[str, int] = field(default_factory=dict)
    outliers: dict[str, int] = field(default_factory=dict)

    @property
    def clean_rows(self) -> int:
        return self.raw_rows - self.dropped_missing - self.duplicates


def read_table(src: str | Path | BinaryIO, name: str | None = None) -> pd.DataFrame:
    name = (name or getattr(src, "name", str(src))).lower()
    try:
        return pd.read_csv(src) if name.endswith(".csv") else pd.read_excel(src)
    except FileNotFoundError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DataError(f"Could not read file: {exc}") from exc


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, Quality]:
    missing_cols = [c for c in FEATURES + [TARGET] if c not in raw.columns]
    if missing_cols:
        raise DataError(f"Missing required columns: {missing_cols}. Expected {FEATURES + [TARGET]}.")

    df = raw[FEATURES + [TARGET]].apply(pd.to_numeric, errors="coerce")
    q = Quality(raw_rows=len(raw), missing=df.isna().sum().astype(int).to_dict())
    df = df.dropna()
    q.dropped_missing = q.raw_rows - len(df)
    n = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    q.duplicates = n - len(df)
    for c in FEATURES:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        q.outliers[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    if len(df) < 50:
        raise DataError(f"Only {len(df)} usable rows after cleaning — need at least 50.")
    return df, q
