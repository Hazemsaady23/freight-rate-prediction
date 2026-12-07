import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error as MAE, mean_squared_error
from pipeline import load
import level_model as LM

tr, va, dmi, cols = load()

def lane_stats(df_fit, resid, k=5):
    g = pd.DataFrame({"lane": df_fit.lane.values, "r": resid}).groupby("lane").r.agg(["sum", "count"])
    return g

def apply_lane(lanes, g, k=5):
    s = g["sum"].reindex(lanes).fillna(0).values; n = g["count"].reindex(lanes).fillna(0).values
    return s / (n + k), n

def fit_predict2(trn, tst, lane=False, params=None):
    feats = LM.STATIC + LM.CAL + ["quote_signal"]
    lvl = LM.daily_level(trn, LM.STATIC)
    L_trn = trn.date.map(lvl).values
    trn = trn.copy(); tst = tst.copy()
    if lane:
        oof = np.zeros(len(trn))
        for a, b in KFold(5, shuffle=True, random_state=1).split(trn):
            oof[b] = LM._gbm(n_estimators=300, learning_rate=.05).fit(trn.iloc[a][LM.STATIC], trn.iloc[a].rpm).predict(trn.iloc[b][LM.STATIC])
        r = np.log(trn.rpm.values / np.exp(L_trn) / oof).clip(-.4, .4)
        prem = np.zeros(len(trn)); nn = np.zeros(len(trn))
        for a, b in KFold(5, shuffle=True, random_state=2).split(trn):
            g = lane_stats(trn.iloc[a], r[a]); prem[b], nn[b] = apply_lane(trn.iloc[b].lane.values, g)
        g = lane_stats(trn, r); tp, tn = apply_lane(tst.lane.values, g)
        trn["lane_prem"], trn["lane_n"], tst["lane_prem"], tst["lane_n"] = prem, nn, tp, tn
        feats = feats + ["lane_prem", "lane_n"]
    p = dict(LM.PARAMS); p.update(params or {})
    m = lgb.LGBMRegressor(**p).fit(trn[feats], trn.rpm / np.exp(L_trn))
    K = 45; recent = lvl.iloc[-K:].mean()
    dm = trn.groupby("date").market_index.mean().reindex(lvl.index).interpolate(); lmi = np.log(dm)
    b = np.polyfit(lmi.values, lvl.values, 1)[0]
    L = recent + 0.5 * b * (np.log(tst.market_index.values) - lmi.iloc[-K:].mean())
    return m.predict(tst[feats]) * np.exp(L) * tst.distance.values

FOLDS = [(5, [6, 7]), (6, [7, 8]), (7, [8, 9]), (8, [9, 10])]
VAR = {"current (final)": dict(), "+ lane history": dict(lane=True),
       "+ leaves=15, min_child=60": dict(params=dict(num_leaves=15, min_child_samples=60)),
       "+ leaves=63": dict(params=dict(num_leaves=63))}
rows = []
for m, ts in FOLDS:
    a, b = tr[tr.month <= m], tr[tr.month.isin(ts)]; y = b.posted_rate.values
    for name, kw in VAR.items():
        p = fit_predict2(a, b, **kw)
        for sc in ([1.0, 1.016, 1.03] if name == "current (final)" else [1.0]):
            rows.append(dict(variant=name + ("" if sc == 1.0 else f" x{sc}"), fold=m, MAE=MAE(y, p * sc), RMSE=mean_squared_error(y, p * sc) ** .5, bias=np.mean(p * sc - y)))
r = pd.DataFrame(rows)
print(r.pivot(index="variant", columns="fold", values="MAE").round(1).assign(mean=lambda d: d.mean(axis=1)).round(1).to_string())
print(r.groupby("variant")[["MAE", "RMSE", "bias"]].mean().round(2).to_string())
