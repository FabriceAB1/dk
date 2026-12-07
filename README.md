# Daily NHL matchup predictor

Run a prediction for today's NHL schedule:

```bash
python3 full_predictor.py
```

Predict a specific date or several consecutive days:

```bash
python3 full_predictor.py --date 2026-12-08 --days 7
```

Predictions are written to `nhl_predictions_YYYY-MM-DD.csv` in the current
directory. Use `--output-dir` to choose another folder.

The script fetches public NHL schedule and standings data and uses a transparent
heuristic based on point percentage, goal differential, recent form, regulation
win percentage, and venue performance. It is not a calibrated betting model.
