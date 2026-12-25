"""Project-wide constants."""
from __future__ import annotations
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_DATA_PATH = BASE_DIR / "CCPP" / "Folds5x2_pp.xlsx"
# DEFAULT_DATA_PATH = "CCPP/Folds5x2_pp.xlsx"
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
RANDOM_STATE = 42
TEST_SIZE = 0.2

FEATURE_INFO = {
    "AT": {"name": "Ambient Temperature", "unit": "°C"},
    "V": {"name": "Exhaust Vacuum", "unit": "cm Hg"},
    "AP": {"name": "Ambient Pressure", "unit": "mbar"},
    "RH": {"name": "Relative Humidity", "unit": "%"},
}
TARGET_INFO = {"name": "Net Electrical Output", "unit": "MW"}

TEAL = "#2DD4BF"
TEAL_LIGHT = "#99F6E4"
SLATE = "#94A3B8"
AMBER = "#FBBF24"
RED = "#F87171"


def label(col: str) -> str:
    """Human label with unit, e.g. 'AT · Ambient Temperature (°C)'."""
    if col == "PE":
        return f"PE · {TARGET_INFO['name']} ({TARGET_INFO['unit']})"
    i = FEATURE_INFO[col]
    return f"{col} · {i['name']} ({i['unit']})"
