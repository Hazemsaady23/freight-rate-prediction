import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error as MAE, mean_squared_error, r2_score, median_absolute_error as MED
from pipeline import load
import level_model as LM

tr, va, dmi, cols = load()
FOLDS = [(5, [6, 7]), (6, [7, 8]), (7, [8, 9]), (8, [9, 10])]

def metrics(y, p):
    return dict(MAE=MAE(y, p), RMSE=mean_squared_error(y, p) ** .5, MAPE=np.mean(np.abs(y - p) / y) * 100,
                MedAE=MED(y, p), R2=r2_score(y, p), Bias=np.mean(p - y))

def baseline(a, b):
    f = lambda d: pd.cut(d.distance, [0, 250, 500, 1000, 1500, 2000, 5000])
    m = a.assign(band=f(a)).groupby(["band", "equip"], observed=True).rpm.median()
    bb = b.assign(band=f(b)); return np.array([m.get((r.band, r.equip), a.rpm.median()) for r in bb.itertuples()]) * b.distance.values

def ridge(a, b):
    sc = StandardScaler().fit(a[cols]); m = Ridge(1.0).fit(sc.transform(a[cols]), np.log(a.posted_rate))
    return np.exp(m.predict(sc.transform(b[cols])))

def gbm_all(a, b):
    m = lgb.LGBMRegressor(**LM.PARAMS).fit(a[cols], a.rpm); return m.predict(b[cols]) * b.distance.values

def two_stage(a, b): return LM.fit_predict(a, b)


def final(a, b): return LM.fit_predict(a, b, lane=True)

MODELS = {"1 Rate-per-mile baseline": baseline, "2 Ridge (log target)": ridge,
          "3 LightGBM all features (L1, rate/mile)": gbm_all, "4 Two-stage level model": two_stage,
          "5 Two-stage + lane history (final)": final}
rows, seg = [], []
for m, ts in FOLDS:
    a, b = tr[tr.month <= m], tr[tr.month.isin(ts)]; y = b.posted_rate.values
    for name, f in MODELS.items():
        p = f(a, b); rows.append(dict(model=name, fold=f"train<=m{m}, test m{ts[0]}-m{ts[1]}", **metrics(y, p)))
        if name.startswith("5"):
            seg.append(b.assign(err=np.abs(y - p), pe=np.abs(y - p) / y * 100, ph=p))
res = pd.DataFrame(rows); res.to_csv("outputs/cv_by_fold.csv", index=False)
summ = res.groupby("model")[["MAE", "RMSE", "MAPE", "MedAE", "R2", "Bias"]].mean().round(2)
summ.to_csv("outputs/cv_summary.csv"); print(summ.to_string())
s = pd.concat(seg)
s["band"] = pd.cut(s.distance, [0, 250, 500, 1000, 1500, 2000, 5000]).astype(str)
bye = s.groupby("equipment").agg(n=("err", "size"), MAE=("err", "mean"), MAPE=("pe", "mean")).round(2)
byb = s.groupby("band").agg(n=("err", "size"), MAE=("err", "mean"), MAPE=("pe", "mean")).round(2)
bye.to_csv("outputs/cv_by_equipment.csv"); byb.to_csv("outputs/cv_by_distance.csv")
print(bye.to_string()); print(byb.to_string())
