# ⚡ CCPP Power Output Predictor

Streamlit app for the Combined Cycle Power Plant regression project.

```
app.py            entry point + navigation
views/            one file per page (overview, explorer, models, tuning, predict, batch, about)
src/              config · data · modeling · charts · services (cached) · ui
tests/            pytest suite for the pure logic
```

## Run
```bash
pip install -r requirements.txt
# place Folds5x2_pp.xlsx in CCPP/  (or upload it from the sidebar)
streamlit run app.py
```

## Test
```bash
pytest -q
```

## Docker
```bash
docker build -t ccpp-app . && docker run -p 8501:8501 -v $(pwd)/CCPP:/app/CCPP ccpp-app
```

## Features
Data-quality report · EDA · 6-model leaderboard + CV · permutation importance · grid-search tuning ·
prediction intervals · sensitivity & response-surface what-ifs · scenario log · batch prediction (CSV/Excel) ·
model export (.joblib).
