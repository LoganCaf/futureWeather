# WeatherGamble (Public)

RL training + evaluation harness for a prediction-market dataset (Kalshi-style), focused on weather series.

This public version includes the framework and toy scripts, but intentionally excludes:
- Private keys / API credentials
- Trained checkpoints
- Real trade databases

## Quickstart (with a synthetic SQLite DB)

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/make_sample_db.py
python run_training.py --db-path data/weather_markets_sample.db --epochs 5 --device cpu --num-envs 10 --eval-every 1
```

## Notes

- Real trading requires Kalshi credentials and your own risk controls. This repo defaults to **dry-run** behavior for any order-submission code.
- The DB schema is in `kalshistartercodepython/sql.py` (markets + trades).

