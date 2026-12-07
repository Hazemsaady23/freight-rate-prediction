import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold

STATIC = ["distance", "log_dist", "hav", "detour", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
          "equip", "weight", "log_weight", "weight_neg_flag", "weight_missing", "weight_capped"]
CAL = ["dow", "is_weekend", "days_to_holiday", "near_holiday"]
PARAMS = dict(objective="l1", n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)


def _gbm(**kw):
    p = dict(PARAMS)
    p.update(kw)
    return lgb.LGBMRegressor(**p)


def daily_level(df, feats, smooth=7):
    oof = np.zeros(len(df))
    for a, b in KFold(5, shuffle=True, random_state=0).split(df):
        m = _gbm(n_estimators=300, learning_rate=0.05).fit(df.iloc[a][feats], df.iloc[a].rpm)
        oof[b] = m.predict(df.iloc[b][feats])
    res = np.log(df.rpm / oof).clip(-0.4, 0.4)
    d = res.groupby(df.date.values).median().sort_index()
    d = d.reindex(pd.date_range(d.index.min(), d.index.max())).interpolate()
    return d.rolling(smooth, center=True, min_periods=1).median()


class LevelModel:
    def __init__(self, K=45, shrink=0.5, smooth=7, seeds=(0,), use_qs=True, lane=True, lane_k=5):
        self.K, self.shrink, self.smooth, self.seeds = K, shrink, smooth, seeds
        self.use_qs, self.lane, self.lane_k = use_qs, lane, lane_k

    @staticmethod
    def _lane_stats(lanes, resid):
        return pd.DataFrame({"lane": lanes, "r": resid}).groupby("lane").r.agg(["sum", "count"])

    def _apply_lane(self, lanes, stats):
        s = stats["sum"].reindex(lanes).fillna(0).values
        n = stats["count"].reindex(lanes).fillna(0).values
        return s / (n + self.lane_k), n

    def fit(self, trn):
        self.feats = STATIC + CAL + (["quote_signal"] if self.use_qs else [])
        self.level = daily_level(trn, STATIC, self.smooth)
        level_trn = trn.date.map(self.level).values
        X = trn.copy()
        if self.lane:
            oof = np.zeros(len(X))
            for a, b in KFold(5, shuffle=True, random_state=1).split(X):
                m = _gbm(n_estimators=300, learning_rate=0.05).fit(X.iloc[a][STATIC], X.iloc[a].rpm)
                oof[b] = m.predict(X.iloc[b][STATIC])
            resid = np.log(X.rpm.values / np.exp(level_trn) / oof).clip(-0.4, 0.4)
            prem, cnt = np.zeros(len(X)), np.zeros(len(X))
            for a, b in KFold(5, shuffle=True, random_state=2).split(X):
                stats = self._lane_stats(X.iloc[a].lane.values, resid[a])
                prem[b], cnt[b] = self._apply_lane(X.iloc[b].lane.values, stats)
            self.lane_stats = self._lane_stats(X.lane.values, resid)
            X["lane_prem"], X["lane_n"] = prem, cnt
            self.feats = self.feats + ["lane_prem", "lane_n"]
        self.models = [_gbm(random_state=s).fit(X[self.feats], X.rpm / np.exp(level_trn)) for s in self.seeds]
        daily_mi = trn.groupby("date").market_index.mean().reindex(self.level.index).interpolate()
        log_mi = np.log(daily_mi)
        self.slope = np.polyfit(log_mi.values, self.level.values, 1)[0]
        self.recent_level = self.level.iloc[-self.K:].mean()
        self.recent_log_mi = log_mi.iloc[-self.K:].mean()
        return self

    def _prepare(self, df):
        X = df.copy()
        if self.lane:
            X["lane_prem"], X["lane_n"] = self._apply_lane(X.lane.values, self.lane_stats)
        return X

    def level_forecast(self, df):
        return self.recent_level + self.shrink * self.slope * (np.log(df.market_index.values) - self.recent_log_mi)

    def static_rpm(self, df):
        X = self._prepare(df)
        return np.mean([m.predict(X[self.feats]) for m in self.models], axis=0)

    def predict(self, df):
        return self.static_rpm(df) * np.exp(self.level_forecast(df)) * df.distance.values

    def explain(self, df):
        actual = self.static_rpm(df)
        typical = np.zeros(len(df))
        for d in range(7):
            alt = df.copy()
            alt["dow"] = d
            alt["is_weekend"] = int(d >= 5)
            typical += self.static_rpm(alt) / 7
        level = np.exp(self.level_forecast(df))
        X = self._prepare(df)
        out = pd.DataFrame({
            "base_rate_per_mile": typical,
            "weekday_factor": actual / typical,
            "market_level_factor": level,
            "distance": df.distance.values,
            "predicted_rate": actual * level * df.distance.values,
        }, index=df.index)
        if self.lane:
            out["lane_history_loads"] = X["lane_n"].values
        return out


def fit_predict(trn, tst, use_qs=True, K=45, beta="fit", smooth=7, shrink=0.5, seeds=(0,), lane=False):
    if not beta:
        shrink = 0.0
    return LevelModel(K=K, shrink=shrink, smooth=smooth, seeds=seeds, use_qs=use_qs, lane=lane).fit(trn).predict(tst)
