import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error as MAE, mean_squared_error, r2_score, median_absolute_error as MED
from features import clean, build, daily_market_index

tr = pd.read_csv("data/train_test.csv"); va = pd.read_csv("data/validation.csv")
dmi = daily_market_index(tr, va)
tr = clean(tr, dmi)
tr, cols = build(tr)
tr["rpm"] = tr.posted_rate / tr.distance

def metrics(y, p):
    return dict(MAE=MAE(y,p), RMSE=mean_squared_error(y,p)**.5, MAPE=np.mean(np.abs(y-p)/y)*100,
                MedAE=MED(y,p), R2=r2_score(y,p), bias=np.mean(p-y))

def fit_predict(name, trn, tst, cols):
    X, Xt = trn[cols], tst[cols]
    if name == "baseline_rpm":
        trn = trn.assign(band=pd.cut(trn.distance,[0,250,500,1000,1500,2000,5000]))
        tst = tst.assign(band=pd.cut(tst.distance,[0,250,500,1000,1500,2000,5000]))
        m = trn.groupby(["band","equip"],observed=True).rpm.median()
        return tst.apply(lambda r: m.get((r.band,r.equip), trn.rpm.median()),axis=1).values * tst.distance.values
    if name == "ridge_log":
        sc = StandardScaler().fit(X); m = Ridge(alpha=1.0).fit(sc.transform(X), np.log(trn.posted_rate))
        return np.exp(m.predict(sc.transform(Xt)))
    base = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
    if name == "lgb_raw":
        m = lgb.LGBMRegressor(**base).fit(X, trn.posted_rate); return m.predict(Xt)
    if name == "lgb_log":
        m = lgb.LGBMRegressor(**base).fit(X, np.log(trn.posted_rate)); return np.exp(m.predict(Xt))
    if name == "lgb_rpm":
        m = lgb.LGBMRegressor(**base).fit(X, trn.rpm); return m.predict(Xt) * tst.distance.values
    if name == "lgb_rpm_huber":
        m = lgb.LGBMRegressor(objective="huber", alpha=0.5, **base).fit(X, trn.rpm); return m.predict(Xt) * tst.distance.values
    if name == "lgb_rpm_l1":
        m = lgb.LGBMRegressor(objective="l1", **base).fit(X, trn.rpm); return m.predict(Xt) * tst.distance.values

names = ["baseline_rpm","ridge_log","lgb_raw","lgb_log","lgb_rpm","lgb_rpm_huber","lgb_rpm_l1"]

rows = []
for k in [6,7,8,9]:
    trn = tr[tr.month <= k]; tst = tr[tr.month == k+1]
    for n in names:
        p = fit_predict(n, trn, tst, cols)
        rows.append(dict(fold=f"train<=m{k}->m{k+1}", model=n, **metrics(tst.posted_rate.values, p)))
res = pd.DataFrame(rows)
print(res.groupby("model")[["MAE","RMSE","MAPE","MedAE","R2","bias"]].mean().round(3).sort_values("MAE"))

trn = tr[tr.month<=8]; tst = tr[tr.month>=9]
clean_mask = ((tst.rpm>1)&(tst.rpm<5)).values
print("\nHoldout Sep-Oct  (all rows vs clean rows rpm in 1..5):")
for n in names:
    p = fit_predict(n, trn, tst, cols); y = tst.posted_rate.values
    a = metrics(y,p); c = metrics(y[clean_mask], p[clean_mask])
    print(f"{n:15s} MAE {a['MAE']:7.1f}  RMSE {a['RMSE']:7.1f} | clean MAE {c['MAE']:7.1f} RMSE {c['RMSE']:7.1f} MAPE {c['MAPE']:.2f}%")
