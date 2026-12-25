import numpy as np
import pandas as pd
import pytest

from src import data, modeling
from src.config import FEATURES


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    n = 600
    AT = rng.uniform(2, 36, n)
    d = pd.DataFrame({"AT": AT, "V": 25 + 1.6 * AT + rng.normal(0, 4, n), "AP": rng.normal(1013, 6, n),
                      "RH": rng.uniform(25, 100, n)})
    d["PE"] = 454 - 1.9 * d.AT - 0.23 * d.V + 0.06 * (d.AP - 1013) - 0.16 * (d.RH - 70) + rng.normal(0, 3, n)
    return d


@pytest.fixture(scope="module")
def art(df):
    return modeling.train_all(df)


def test_all_models_trained(art):
    assert set(art.names) == set(modeling.build_models())
    assert art.best["R2"] > 0.9


def test_simple_model_uses_only_AT(art):
    assert art.fitted["Simple Linear Regression"][1] == ["AT"]


def test_interval_ordering_and_width(art, df):
    out = modeling.predict_interval(art, "KNN Regressor", df[FEATURES].head(20), 0.9)
    assert (out.PE_lower < out.PE_predicted).all() and (out.PE_predicted < out.PE_upper).all()
    wide = modeling.predict_interval(art, "KNN Regressor", df[FEATURES].head(1), 0.95)
    narrow = modeling.predict_interval(art, "KNN Regressor", df[FEATURES].head(1), 0.8)
    assert (wide.PE_upper - wide.PE_lower).iloc[0] > (narrow.PE_upper - narrow.PE_lower).iloc[0]


def test_add_model_does_not_mutate(art):
    pipe, cols = modeling.build_models()["KNN Regressor"]
    pipe.set_params(m__n_neighbors=9).fit(art.X_tr[cols], art.y_tr)
    n_before = len(art.results)
    new = modeling.add_model(art, "KNN Regressor (tuned)", pipe, cols)
    assert len(art.results) == n_before and len(new.results) == n_before + 1


def test_export_roundtrip(art, df):
    import io, joblib
    obj = joblib.load(io.BytesIO(modeling.export_model(art, "SVR")))
    assert obj["features"] == FEATURES
    assert obj["model"].predict(df[FEATURES].head(3)).shape == (3,)


def test_clean_reports_quality(df):
    dirty = pd.concat([df, df.head(10)], ignore_index=True)
    dirty.loc[300, "AT"] = None
    clean, q = data.clean(dirty)
    assert q.duplicates == 10 and q.dropped_missing == 1 and len(clean) == len(df) - 1


def test_clean_rejects_missing_columns(df):
    with pytest.raises(data.DataError):
        data.clean(df.drop(columns=["RH"]))
