import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import mean_absolute_error as MAE
from features import clean, build, daily_market_index
import level_model as LM
tr = pd.read_csv("data/train_test.csv"); va = pd.read_csv("data/validation.csv")
dmi = daily_market_index(tr, va)
tr = clean(tr, dmi); tr, cols = build(tr); tr["rpm"] = tr.posted_rate / tr.distance
base = dict(LM.PARAMS)
def bench(trn, tst):
    m = lgb.LGBMRegressor(**base).fit(trn[cols], trn.rpm); return m.predict(tst[cols])*tst.distance.values
variants = {
 "A all-features GBM (benchmark)": lambda a,b: bench(a,b),
 "B level K=14, no qs": lambda a,b: LM.fit_predict(a,b,use_qs=False,K=14),
 "C level K=14, qs": lambda a,b: LM.fit_predict(a,b,use_qs=True,K=14),
 "D level K=28, qs": lambda a,b: LM.fit_predict(a,b,use_qs=True,K=28),
 "E level K=14, qs, beta=.5 mi": lambda a,b: LM.fit_predict(a,b,use_qs=True,K=14,beta=.5),
 "F level K=60, qs": lambda a,b: LM.fit_predict(a,b,use_qs=True,K=60),
}
folds = [(5,[6,7]),(6,[7,8]),(7,[8,9]),(8,[9,10])]   # train<=m, test months
rows=[]
for m,ts in folds:
    a = tr[tr.month<=m]; b = tr[tr.month.isin(ts)]; y=b.posted_rate.values; cm=((b.rpm>1)&(b.rpm<5)).values
    for k,f in variants.items():
        p=f(a,b); rows.append(dict(model=k,fold=f"<=m{m}",MAE=MAE(y,p),cleanMAE=MAE(y[cm],p[cm]),bias=(p-y)[cm].mean()))
r=pd.DataFrame(rows)
print(r.pivot(index="model",columns="fold",values="MAE").round(1).assign(mean=lambda d:d.mean(axis=1)).to_string())
print(); print(r.groupby("model")[["MAE","cleanMAE","bias"]].mean().round(2).to_string())
