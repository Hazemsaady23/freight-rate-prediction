import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, lightgbm as lgb
from features import clean, build, daily_market_index
tr = pd.read_csv("data/train_test.csv"); va = pd.read_csv("data/validation.csv")
dmi = daily_market_index(tr, va)
tr = clean(tr, dmi); tr, cols = build(tr); tr["rpm"] = tr.posted_rate / tr.distance

static = ["distance","log_dist","hav","detour","pickup_lat","pickup_lon","delivery_lat","delivery_lon","equip","weight","log_weight"]
base = dict(objective="l1", n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30, verbose=-1, random_state=0)

from sklearn.model_selection import KFold
oof = np.zeros(len(tr))
for a,b in KFold(5,shuffle=True,random_state=0).split(tr):
    oof[b] = lgb.LGBMRegressor(**base).fit(tr.iloc[a][static], tr.iloc[a].rpm).predict(tr.iloc[b][static])
tr["res"] = np.log(tr.rpm/oof).clip(-0.4,0.4)
daily = tr.groupby("date").agg(res=("res","median"), mi=("market_index","mean"), qs=("quote_signal","mean"), n=("res","size"))
print("daily res std", daily.res.std().round(4), " row-level res std (clipped)", tr.res.std().round(4))
for lag in [-14,-7,-3,0,3,7,14]:
    print("lag",lag,"corr(res, mi shifted)", round(daily.res.corr(daily.mi.shift(lag)),3))
print("corr res vs log mi", round(daily.res.corr(np.log(daily.mi)),3))

print(daily.groupby(daily.index.month).agg(res=("res","mean"),mi=("mi","mean")).round(3).T.to_string())

print("daily res autocorr lag1,7:", round(daily.res.autocorr(1),3), round(daily.res.autocorr(7),3))

tr["qb"] = pd.qcut(tr.quote_signal, 10)
print(tr.groupby("qb",observed=True).res.mean().round(4).to_dict())
tr["resid_after_daily"] = tr.res - tr.date.map(daily.res)
print("corr(row res - daily res, qs):", round(tr.resid_after_daily.corr(tr.quote_signal),3), " by equip:", tr.groupby("equipment").apply(lambda g: g.resid_after_daily.corr(g.quote_signal)).round(3).to_dict())

print("dow", tr.groupby("dow").res.mean().round(4).to_dict())
print("lane-level: share of res var explained by lane mean:", round(1 - (tr.res - tr.groupby("lane").res.transform("mean")).var()/tr.res.var(),3))
