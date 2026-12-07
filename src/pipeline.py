import pandas as pd, numpy as np
from features import clean, build, daily_market_index
DATA = "data"

def load():
    tr = pd.read_csv(f"{DATA}/train_test.csv"); va = pd.read_csv(f"{DATA}/validation.csv")
    dmi = daily_market_index(tr, va)
    tr = clean(tr, dmi); tr, cols = build(tr); tr["rpm"] = tr.posted_rate / tr.distance
    va = clean(va, dmi); va, _ = build(va)
    return tr, va, dmi, cols
