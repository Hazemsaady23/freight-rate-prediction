import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd
from features import clean, build, daily_market_index
import level_model as LM
tr = pd.read_csv("data/train_test.csv"); va = pd.read_csv("data/validation.csv")
dmi = daily_market_index(tr, va)
tr = clean(tr, dmi); tr, cols = build(tr); tr["rpm"] = tr.posted_rate / tr.distance
lvl = LM.daily_level(tr, LM.STATIC, smooth=7)
d = pd.DataFrame({"L": lvl}); d["mi"] = dmi.reindex(d.index).interpolate(); d["lmi"]=np.log(d.mi); d["t"]=np.arange(len(d))/30.0
import numpy.linalg as la
def fit(X,y): 
    X=np.c_[np.ones(len(X)),X]; b=la.lstsq(X,y,rcond=None)[0]; return b, 1-((y-X@b)**2).sum()/((y-y.mean())**2).sum()
for name,cs in [("lmi",["lmi"]),("t",["t"]),("lmi+t",["lmi","t"])]:
    b,r2=fit(d[cs].values,d.L.values); print(name,"coef",b.round(4),"R2",round(r2,3))

doy = d.index.dayofyear.values
S=np.c_[np.sin(2*np.pi*doy/365),np.cos(2*np.pi*doy/365)]
b,r2=fit(S,d.L.values); print("annual sinusoid R2",round(r2,3))
b,r2=fit(np.c_[S,d.t.values],d.L.values); print("sinusoid+trend R2",round(r2,3))
print("mi vs sinusoid R2", round(fit(S,d.lmi.values)[1],3))

print(d.assign(m=d.index.month).groupby("m")[["L","mi"]].mean().round(3).T.to_string())
print("Nov/Dec mi", dmi[dmi.index>="2025-11-01"].groupby(dmi[dmi.index>="2025-11-01"].index.month).mean().round(3).to_dict())

print("mi daily autocorr1", round(d.mi.autocorr(1),3))

rows=[]
full_idx = d.index
for m in [5,6,7,8]:
    cut = pd.Timestamp(f"2025-{m:02d}-01")+pd.offsets.MonthEnd(0)
    h = d[d.index<=cut]; f = d[(d.index>cut)&(d.index<=cut+pd.Timedelta(days=61))]
    pers = {K:h.L.iloc[-K:].mean() for K in (14,28,60)}
    rec = {f"pers{K}":np.abs(f.L-v).mean() for K,v in pers.items()}
    for name,cs in [("mi_only",["lmi"]),("trend",["t"]),("mi+trend",["lmi","t"])]:
        b,_=fit(h[cs].values,h.L.values); pred=np.c_[np.ones(len(f)),f[cs].values]@b
        rec[name]=np.abs(f.L-pred).mean()

        if True:
            rpred=np.c_[np.ones(len(h.iloc[-28:])),h.iloc[-28:][cs].values]@b
            rec[name+"_anch"]=np.abs(f.L-(h.L.iloc[-28:].mean()+pred-rpred.mean())).mean()
    rows.append(dict(fold=f"<=m{m}",**rec))
print(pd.DataFrame(rows).set_index("fold").round(4).T.assign(mean=lambda x:x.mean(axis=1)).round(4).to_string())
