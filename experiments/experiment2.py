import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import mean_absolute_error as MAE
from features import clean, build, daily_market_index
tr = pd.read_csv("data/train_test.csv"); va = pd.read_csv("data/validation.csv")
dmi = daily_market_index(tr, va)
tr = clean(tr, dmi); tr, cols = build(tr); tr["rpm"] = tr.posted_rate / tr.distance
base = dict(objective="l1", n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)

m = lgb.LGBMRegressor(**base).fit(tr[cols], tr.rpm); r = tr.rpm / m.predict(tr[cols])
print("ratio quantiles", np.quantile(r,[.001,.005,.01,.05,.5,.95,.99,.995,.999]).round(2))
print("share ratio>1.8:", (r>1.8).mean().round(4), " <0.55:", (r<0.55).mean().round(4))
print("outlier by equipment", tr.assign(o=(r>1.8)|(r<0.55)).groupby("equipment").o.mean().round(4).to_dict())
print("outlier by month", tr.assign(o=(r>1.8)|(r<0.55)).groupby("month").o.mean().round(4).round(4).to_dict())

trn, tst = tr[tr.month<=8], tr[tr.month>=9]
cm = ((tst.rpm>1)&(tst.rpm<5)).values
def run(c, label):
    m = lgb.LGBMRegressor(**base).fit(trn[c], trn.rpm); p = m.predict(tst[c])*tst.distance.values; y=tst.posted_rate.values
    print(f"{label:34s} MAE {MAE(y,p):6.1f}  clean MAE {MAE(y[cm],p[cm]):6.1f}")
    return m
full = run(cols, "all features")
run([c for c in cols if c not in ("market_index","mi_missing")], "- market_index")
run([c for c in cols if c not in ("quote_signal",)], "- quote_signal")
run([c for c in cols if c not in ("market_index","mi_missing","quote_signal")], "- both signals")
run([c for c in cols if c not in ("doy","dom","month")], "- doy/dom/month")
run([c for c in cols if c not in ("pickup_lat","pickup_lon","delivery_lat","delivery_lon")], "- raw lat/lon")
imp = pd.Series(full.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
print((imp/imp.sum()).round(3).head(10).to_dict())
