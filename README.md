# WeatherGamble

PyTorch reinforcement-learning training and evaluation for weather prediction-market time series. The project uses SQLite-backed market episodes, a Transformer value model, parallel environment training, checkpointing, validation splits, and dry-run order evaluation.

## Engineering Work

- Transformer model and DQN-style agent implemented in PyTorch.
- SQLite dataset loader that groups market observations into episodes.
- Parallel environment training with replay, target-network updates, and checkpoint resume.
- Validation reporting by market and aggregate reward.
- Separate daily evaluation and order-planning paths.
- Dry-run default for any order-submission workflow.

## Reproducible Quickstart

Generate a synthetic SQLite dataset and run a short CPU training pass:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/make_sample_db.py
python run_training.py --db-path data/weather_markets_sample.db --epochs 5 --device cpu --num-envs 10 --eval-every 1
```

## Repository Map

- `models/transformer.py`: sequence model.
- `agents/rl_agent.py`: actions, replay, and agent updates.
- `training.py`: datasets, training, profiling, and evaluation.
- `run_training.py`: configurable training entrypoint.
- `evaluate_day.py`: daily market evaluation.
- `auto_trade_day.py`: guarded dry-run/live execution path.
- `kalshistartercodepython/sql.py`: market and trade schema.

## Credentials And Execution

Synthetic-data training does not require credentials. Live API access requires locally supplied Kalshi credentials through environment variables; `.env`, PEM files, checkpoints, and trading databases are excluded from version control. Order execution defaults to dry-run behavior.
