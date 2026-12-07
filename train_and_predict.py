import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import joblib
import numpy as np
import pandas as pd
from features import clean, build
from pipeline import load
from level_model import LevelModel

SEEDS = (0, 1, 2)
tr, va, dmi, cols = load()

model = LevelModel(seeds=SEEDS, lane=True).fit(tr)

pred = model.predict(va)
tmpl = pd.read_csv("data/validation_predictions_template.csv")
out = pd.DataFrame({"load_id": va.load_id.values, "predicted_rate": np.round(pred, 2)})
out = tmpl[["load_id"]].merge(out, on="load_id", how="left")
assert out.predicted_rate.notna().all() and (out.predicted_rate > 0).all() and len(out) == 12000
out.to_csv("validation_predictions.csv", index=False)
print("validation predictions:", out.predicted_rate.describe().round(1).to_dict())

dec = pd.read_csv("data/december_chart_inputs.csv")
coord = lambda c, side: tr.loc[tr[side] == c, [f"{side}_lat", f"{side}_lon"]].iloc[0].values
p_lat, p_lon = coord("Lexington", "pickup")
d_lat, d_lon = coord("Fort Wayne", "delivery")
x = dec.drop(columns="predicted_rate").copy()
x["pickup_lat"], x["pickup_lon"], x["delivery_lat"], x["delivery_lon"] = p_lat, p_lon, d_lat, d_lon
x["market_index"] = pd.to_datetime(x["date"]).map(dmi)
x["quote_signal"] = float(va.quote_signal.median())
x = clean(x, dmi)
x, _ = build(x)
dec["predicted_rate"] = np.round(model.predict(x), 2)
dec.to_csv("december_predictions.csv", index=False)
print("December:", dec.predicted_rate.describe().round(1).to_dict())

cities = {}
for side in ("pickup", "delivery"):
    for frame in (tr, va):
        for row in frame.groupby(side)[[f"{side}_lat", f"{side}_lon"]].first().itertuples():
            cities.setdefault(row.Index, (row[1], row[2]))
ratio = float((tr.distance / tr.hav).median())
bundle = dict(model=model, cities=cities, daily_market_index=dmi,
              quote_signal=float(va.quote_signal.median()), distance_ratio=ratio)
import os
os.makedirs("models", exist_ok=True)
joblib.dump(bundle, "models/model.joblib")
print("saved models/model.joblib")
