import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import joblib
import numpy as np
import pandas as pd
from features import clean, build, haversine

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


def load_bundle():
    if not os.path.exists("models/model.joblib"):
        sys.exit("models/model.joblib not found. Run: python train_and_predict.py")
    return joblib.load("models/model.joblib")


def main():
    p = argparse.ArgumentParser(description="Quote a freight rate and show how it is made up.")
    p.add_argument("--pickup", required=True)
    p.add_argument("--delivery", required=True)
    p.add_argument("--equipment", required=True, choices=EQUIPMENT)
    p.add_argument("--weight", type=float, required=True)
    p.add_argument("--date", required=True, help="YYYY-MM-DD")
    p.add_argument("--distance", type=float, help="miles; estimated from the cities if omitted")
    p.add_argument("--quote-signal", type=float)
    a = p.parse_args()

    b = load_bundle()
    lookup = {c.lower(): c for c in b["cities"]}
    for label, city in (("pickup", a.pickup), ("delivery", a.delivery)):
        if city.lower() not in lookup:
            sys.exit(f"Unknown {label} city '{city}'. Known cities: {', '.join(sorted(b['cities']))}")
    pickup, delivery = lookup[a.pickup.lower()], lookup[a.delivery.lower()]
    if pickup == delivery:
        sys.exit("Pickup and delivery must differ.")
    (plat, plon), (dlat, dlon) = b["cities"][pickup], b["cities"][delivery]

    date = pd.Timestamp(a.date)
    dmi = b["daily_market_index"]
    if date in dmi.index:
        market_index = float(dmi[date])
    else:
        market_index = float(dmi.iloc[-1])
        print(f"Note: no market_index for {a.date}; using the latest known value ({dmi.index[-1].date()}).")

    distance = a.distance or round(float(haversine(plat, plon, dlat, dlon)) * b["distance_ratio"], 1)
    row = pd.DataFrame([dict(pickup=pickup, delivery=delivery, pickup_lat=plat, pickup_lon=plon,
                             delivery_lat=dlat, delivery_lon=dlon, distance=distance, equipment=a.equipment,
                             weight=a.weight, date=date, market_index=market_index,
                             quote_signal=a.quote_signal if a.quote_signal is not None else b["quote_signal"])])
    row = clean(row, dmi)
    row, _ = build(row)
    e = b["model"].explain(row).iloc[0]

    print(f"\n{pickup} -> {delivery} | {a.equipment} | {a.weight:,.0f} lb | {date.date()} ({date.day_name()})")
    print(f"Distance                : {distance:,.1f} miles")
    print(f"Base rate per mile      : ${e.base_rate_per_mile:.3f}")
    print(f"Weekday factor          : x{e.weekday_factor:.3f}")
    print(f"Market level factor     : x{e.market_level_factor:.3f}")
    print(f"Lane history            : {int(e.lane_history_loads)} past loads on this lane")
    print(f"Predicted rate          : ${e.predicted_rate:,.2f}  (${e.predicted_rate / distance:.3f} per mile)")


if __name__ == "__main__":
    main()
