# Freight rate prediction

Predicts the posted rate (USD) for freight loads. The model is trained on `data/train_test.csv` (Jan to Oct 2025)
and used to predict `data/validation.csv` (Nov and Dec 2025, 12,000 loads) and the fixed December chart lane.

## How to run

```bash
python -m pip install -r requirements.txt
python evaluate.py            # time-based validation, writes outputs/*.csv (about 3 min)
python train_and_predict.py   # writes validation_predictions.csv and december_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

The four input files go in `data/`: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`
and `december_chart_inputs.csv`. I used Python 3.13, but anything from 3.11 up should work.

To get a quote for a single load (run `train_and_predict.py` first so the model is saved):

```bash
python predict_rate.py --pickup Lexington --delivery "Fort Wayne" --equipment "Dry Van" --weight 32000 --date 2025-12-15
```

It prints the predicted rate and how it is built up: base rate per mile, weekday effect, market level and how many
past loads the lane has. If you leave out `--distance` it is estimated from the two cities.

## What is in the repo

| Path | What it is |
|---|---|
| `src/features.py` | Cleaning and feature engineering, shared by training, validation and December |
| `src/level_model.py` | The final model |
| `src/pipeline.py` | Loads and prepares the data |
| `evaluate.py` | Time-based validation of 5 models |
| `train_and_predict.py` | Trains the final model and writes the predictions |
| `predict_rate.py` | Command-line quote tool |
| `experiments/` | The tests I ran to decide on the design |
| `outputs/` | Validation results as CSV |
| `report/` | The write-up (PDF and DOCX) |

## Approach

1. **Cleaning.** Negative weights were sign errors, so I took the absolute value. Missing weights get the median for that
   equipment type. Missing `market_index` gets the average for that date. Each of these keeps a flag column, so the model
   can see which rows were fixed.
2. **Rate per mile, not rate.** Distance explains most of the price, so the model predicts rate per mile (LightGBM, L1 loss)
   and multiplies by the distance afterwards.
3. **Market level kept apart from the load.** The price level moves over time, and the validation months are in the future.
   I estimate a daily market level from the training residuals and train the main model on prices with that level
   removed. For new dates the level is the average of the last 45 days, nudged by half of what `market_index` suggests.
   Using the full `market_index` effect over-reacted, and half gave the most stable error.
4. **Lane history.** For each lane I add how much it has usually priced above or below the model (shrunk toward zero
   when a lane has few loads) and how many loads it has. This is calculated out-of-fold so a row never sees its own label.
5. **Validation in time order only.** Train on months up to *m*, test on the next two months, repeated 4 times. A random
   split would let the model see the same market level on both sides and look better than it really is.

## Results

Average over the 4 folds, each testing two months ahead:

| Model | MAE | MedAE | MAPE % | RMSE |
|---|---|---|---|---|
| Rate-per-mile baseline | 148.9 | 70.1 | 6.49 | 645.6 |
| Ridge (log target) | 145.7 | 61.3 | 6.10 | 642.9 |
| LightGBM, all features | 135.7 | 49.0 | 5.63 | 640.8 |
| Two-stage level model | 105.2 | 34.3 | 4.46 | 632.4 |
| **Two-stage + lane history (final)** | **104.3** | **33.6** | **4.42** | **632.1** |

RMSE hardly changes between models. About 1.4% of labels are extreme values (rate per mile above 5 or below 1) spread
evenly across equipment and months, and they look like random noise. They dominate RMSE, so I used MAE and MedAE to
compare models.

## Limits

- The November and December market level cannot be checked. It is forecast from recent history plus `market_index`,
  and this is the biggest risk.
- The values 45 days and one half were picked from a small grid on the same 4 folds, so the numbers above are
  slightly optimistic.
- About 12% of validation loads are on lanes that never appear in training. They rely on coordinates and distance.
- The December chart file has no `quote_signal`, so I use the median value from the validation file.
