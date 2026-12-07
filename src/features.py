import numpy as np
import pandas as pd

HOLIDAYS = pd.to_datetime(["2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-06-19",
                           "2025-07-04", "2025-09-01", "2025-10-13", "2025-11-11",
                           "2025-11-27", "2025-12-25", "2025-12-31"])


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


def daily_market_index(*frames):
    allx = pd.concat([f[["date", "market_index"]] for f in frames if "market_index" in f]).copy()
    allx["date"] = pd.to_datetime(allx["date"])
    return allx.dropna().groupby("date").market_index.mean()


def clean(df, daily_mi=None):
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["weight_neg_flag"] = (d["weight"] < 0).astype(int)
    d["weight"] = d["weight"].abs()
    d["weight_missing"] = d["weight"].isna().astype(int)
    d["weight"] = d["weight"].fillna(d.groupby("equipment")["weight"].transform("median"))
    d["weight"] = d["weight"].fillna(31000.0)
    d["weight_capped"] = (d["weight"] >= 47500).astype(int)
    if "market_index" in d:
        d["mi_missing"] = d["market_index"].isna().astype(int)
        if daily_mi is not None:
            d["market_index"] = d["market_index"].fillna(d["date"].map(daily_mi))
        d["market_index"] = d["market_index"].fillna(d["market_index"].median())
    return d


def build(df, use_signals=True):
    d = df.copy()
    d["hav"] = haversine(d.pickup_lat, d.pickup_lon, d.delivery_lat, d.delivery_lon)
    d["log_dist"] = np.log(d["distance"])
    d["detour"] = d["distance"] / d["hav"].clip(lower=1)
    d["dow"] = d.date.dt.dayofweek
    d["dom"] = d.date.dt.day
    d["month"] = d.date.dt.month
    d["doy"] = d.date.dt.dayofyear
    d["is_weekend"] = (d.dow >= 5).astype(int)
    h = HOLIDAYS.values.astype("datetime64[D]")
    dd = d.date.values.astype("datetime64[D]")
    d["days_to_holiday"] = np.min(np.abs(dd[:, None] - h[None, :]).astype(int), axis=1)
    d["near_holiday"] = (d.days_to_holiday <= 2).astype(int)
    d["equip"] = d.equipment.map({"Dry Van": 0, "Reefer": 1, "Flatbed": 2})
    d["log_weight"] = np.log(d["weight"].clip(lower=1))
    d["lane"] = d.pickup + ">" + d.delivery
    cols = ["distance", "log_dist", "hav", "detour", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
            "equip", "weight", "log_weight", "weight_neg_flag", "weight_missing", "weight_capped",
            "dow", "dom", "month", "doy", "is_weekend", "days_to_holiday", "near_holiday"]
    if use_signals:
        cols += ["market_index", "quote_signal", "mi_missing"]
    return d, cols
