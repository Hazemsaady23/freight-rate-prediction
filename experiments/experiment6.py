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
 "D persist K=28": lambda a,b: LM.fit_predict(a,b,K=28),
 "G persist K=28 + fitted mi": lambda a,b: LM.fit_predict(a,b,K=28,beta="fit"),
 "H persist K=28 + 0.5*fitted mi": lambda a,b: LM.fit_predict(a,b,K=28,beta="fit",shrink=.5),
 "I persist K=45 + 0.5*fitted mi": lambda a,b: LM.fit_predict(a,b,K=45,beta="fit",shrink=.5),
 "F persist K=60": lambda a,b: LM.fit_predict(a,b,K=60),
}
folds = [(5,[6,7]),(6,[7,8]),(7,[8,9]),(8,[9,10])]
rows=[]
for m,ts in folds:
    a = tr[tr.month<=m]; b = tr[tr.month.isin(ts)]; y=b.posted_rate.values; cm=((b.rpm>1)&(b.rpm<5)).values
    for k,f in variants.items():
        p=f(a,b); rows.append(dict(model=k,fold=f"<=m{m}",MAE=MAE(y,p),cleanMAE=MAE(y[cm],p[cm]),bias=(p-y)[cm].mean()))
r=pd.DataFrame(rows)
print(r.pivot(index="model",columns="fold",values="MAE").round(1).assign(mean=lambda d:d.mean(axis=1)).to_string())
print(); print(r.groupby("model")[["MAE","cleanMAE","bias"]].mean().round(2).to_string())
