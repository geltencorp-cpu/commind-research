"""여러 모델 한꺼번에 비교 (AutoML 방식, PyCaret 의 compare_models 와 같은 생각).

교수님 피드백(2026-12-21): "라쏘를 포함해 여러 모델로 돌려 보기".
지금 모델(규제 선형회귀·XGBoost)과 똑같은 조건에서 10여 개 모델을 돌려 성능을 나란히 비교한다.

두 가지 조건
  A. same  : 지금 모델과 같은 조건. 주요 지표 + 보정 변수, 학습 = 가상 + 실제(실제 무게 ×REAL_WEIGHT)
  B. allfeat: 실제 참여자만, 원시 기록에서 계산한 지표 전체(B·C·D·K·N·M) + 보정 변수.
             라쏘처럼 '스스로 지표를 고르는' 모델이 장점을 보이는지 확인

성능은 CLAUDE.md 원칙 1 대로 실제 데이터의 LOOCV 로만 잰다:
실제 한 명을 빼고 (가상 + 나머지 실제로) 학습한 모델이 그 사람을 얼마나 맞히는지.
결과 파일(server/data/model_compare.json)에는 모델별 숫자만 남기고 사람별 값은 남기지 않는다.
"""
import datetime as dt
import json
import os
import re
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from . import paths
from .config import ADJUST, MIN_REAL_FOR_PERF, TARGETS, feature_list
from .model import XGB_PARAMS, _metrics

N_JOBS = int(os.environ.get("COMMIND_TRAIN_JOBS", "4"))
OUT = paths.DATA / "model_compare.json"
FEATURE_RE = re.compile(r"^[BCDKMN]\d{2}_")


class _Wrap:
    """표준화(선택) + sklearn 모델. 무게(sample_weight)를 못 받는 모델은 무게 없이 학습"""

    def __init__(self, make, scale=True):
        self.make, self.scale = make, scale

    def fit(self, X, y, w=None):
        if self.scale:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
            X = (X - self.mu) / self.sd
        self.m = self.make()
        try:
            self.m.fit(X, y, sample_weight=w)
        except TypeError:
            self.m.fit(X, y)
        return self

    def _x(self, X):
        return (X - self.mu) / self.sd if self.scale else X

    def predict(self, X):
        return self.m.predict(self._x(X))


RIDGE_ALPHAS = np.logspace(-2, 3, 30)


class _LassoRidge:
    """라쏘로 지표를 고르고, 고른 지표만으로 릿지(강도 자동)를 학습.
    LOOCV 의 매 회 안쪽(학습에 쓰는 사람들)에서만 고르므로, 빠진 사람은 고를 때 쓰이지 않음"""

    def fit(self, X, y, w=None):
        self.sel = MODELS["lasso"][1]().fit(X, y, w)
        self.keep = np.where(np.abs(self.sel.m.coef_) > 1e-8)[0]
        if len(self.keep) == 0:   # 하나도 안 남으면 평균으로 예측
            self.mean = float(np.average(y, weights=w))
            return self
        self.r = _Wrap(lambda: RidgeCV(alphas=RIDGE_ALPHAS)).fit(X[:, self.keep], y, w)
        return self

    def predict(self, X):
        if len(self.keep) == 0:
            return np.full(len(X), self.mean)
        return self.r.predict(X[:, self.keep])


class _Avg:
    """평균 앙상블: 규제 선형회귀 + XGBoost 예측의 평균"""

    def fit(self, X, y, w=None):
        self.parts = [MODELS["ridge"][1]().fit(X, y, w), MODELS["xgboost"][1]().fit(X, y, w)]
        return self

    def predict(self, X):
        return np.mean([p.predict(X) for p in self.parts], axis=0)


def _xgb():
    from xgboost import XGBRegressor
    return XGBRegressor(**XGB_PARAMS)


def _n_alphas(cls, n):
    """scikit-learn 버전에 따라 이름이 다름 (1.7 이전 n_alphas, 이후 alphas=정수)"""
    import inspect
    return {"n_alphas": n} if "n_alphas" in inspect.signature(cls).parameters else {"alphas": n}


# 키: (화면 이름, 만드는 함수, 종류). 종류: 기준선 / 선형 / 거리·커널 / 트리 / 앙상블
MODELS = {
    "baseline": ("평균으로 찍기 (기준선)", lambda: _Wrap(DummyRegressor, scale=False), "기준선"),
    "ols": ("선형회귀 (규제 없음)", lambda: _Wrap(LinearRegression), "선형"),
    "ridge": ("릿지 · 강도 고정 (지금 후보)", lambda: _Wrap(lambda: Ridge(alpha=1.0)), "선형"),
    "ridgecv": ("릿지 · 강도 자동", lambda: _Wrap(lambda: RidgeCV(alphas=RIDGE_ALPHAS)), "선형"),
    "lasso": ("라쏘", lambda: _Wrap(lambda: LassoCV(cv=5, **_n_alphas(LassoCV, 50), max_iter=20000, random_state=7)), "선형"),
    "enet": ("엘라스틱넷", lambda: _Wrap(lambda: ElasticNetCV(l1_ratio=[.2, .5, .8], cv=5, **_n_alphas(ElasticNetCV, 40),
                                                          max_iter=20000, random_state=7)), "선형"),
    "huber": ("후버 회귀 (이상값에 강함)", lambda: _Wrap(lambda: HuberRegressor(alpha=1.0, max_iter=2000)), "선형"),
    "knn": ("K-최근접 이웃", lambda: _Wrap(lambda: KNeighborsRegressor(n_neighbors=7, weights="distance")), "거리·커널"),
    "svr": ("서포트 벡터 회귀", lambda: _Wrap(lambda: SVR(C=10.0, epsilon=1.0)), "거리·커널"),
    "rf": ("랜덤포레스트", lambda: _Wrap(lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                                                  random_state=7, n_jobs=1), scale=False), "트리"),
    "et": ("엑스트라 트리", lambda: _Wrap(lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3,
                                                                random_state=7, n_jobs=1), scale=False), "트리"),
    "gbr": ("그래디언트 부스팅", lambda: _Wrap(lambda: GradientBoostingRegressor(
        n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=7), scale=False), "트리"),
    "xgboost": ("XGBoost (지금 후보)", lambda: _Wrap(_xgb, scale=False), "트리"),
    "lasso_ridge": ("라쏘로 고르고 릿지로 학습", _LassoRidge, "선형"),
    "avg": ("평균 앙상블 (릿지 + XGBoost)", _Avg, "앙상블"),
}
CURRENT = ("ridge", "xgboost")   # 지금 서버 모델 후보 (v4)


def _picked(model):
    """라쏘 계열이면 이번 회에 남긴 지표 번호 (안정성 확인용), 아니면 None"""
    if isinstance(model, _LassoRidge):
        return [int(j) for j in model.keep]
    m = getattr(model, "m", None)
    if isinstance(m, LassoCV):
        return [int(j) for j in np.where(np.abs(m.coef_) > 1e-8)[0]]
    return None


def _one(make, X, y, w, i):
    m = np.ones(len(y), bool)
    m[i] = False
    model = make().fit(X[m], y[m], None if w is None else w[m])
    return float(model.predict(X[i:i + 1])[0]), _picked(model)


def _loocv_real(make, X, y, w, real_idx):
    """실제 참여자 한 명씩 빼고 학습해 그 사람을 예측. (예측, 회마다 라쏘가 남긴 지표) 반환"""
    out = Parallel(n_jobs=N_JOBS)(delayed(_one)(make, X, y, w, i) for i in real_idx)
    return np.array([o[0] for o in out]), [o[1] for o in out]


def _lasso_pick(X, y, w, cols):
    """전체 데이터로 라쏘를 학습해 남긴 지표 (가중치가 0이 아닌 것)"""
    m = MODELS["lasso"][1]().fit(X, y, w)
    coef = m.m.coef_
    keep = [[c, float(v)] for c, v in zip(cols, coef) if abs(v) > 1e-8]
    return {"alpha": float(m.m.alpha_), "n_kept": len(keep), "n_all": len(cols),
            "kept": sorted(keep, key=lambda x: -abs(x[1]))}


def _run_setting(df, real, feats_of, weight, log, models):
    res = {}
    real_idx = np.where(real)[0]
    for key, t in TARGETS.items():
        cols = feats_of(t)
        X = df[cols].astype(float)
        X = X.fillna(X.median()).fillna(0).to_numpy()
        y = df[t["col"]].astype(float).to_numpy()
        w = df["weight"].astype(float).to_numpy() if weight else None
        yr = y[real_idx]
        rows = []
        stab = None
        for mk in models:
            name, make, kind = MODELS[mk]
            t0 = time.time()
            p, picks = _loocv_real(make, X, y, w, real_idx)
            if mk == "lasso" and picks and picks[0] is not None:
                cnt = np.zeros(len(cols))
                for pk in picks:
                    cnt[pk] += 1
                stab = {"n_folds": len(picks), "freq": {c: float(cnt[j] / len(picks)) for j, c in enumerate(cols) if cnt[j] > 0}}
            with np.errstate(all="ignore"):
                m = _metrics(yr, p)
            m.pop("loa", None)
            if mk == "baseline" or np.std(p) < 1e-9:
                m["r"] = None   # 모두 같은 값을 예측하면 r 을 정의할 수 없음
            rows.append({"key": mk, "name": name, "kind": kind, "current": mk in CURRENT,
                         "sec": round(time.time() - t0, 1), **m})
            log.append(f"  {t['name']} · {name}: r {m['r'] if m['r'] is None else round(m['r'], 2)}  "
                       f"평균 오차 {m['mae']:.1f}  ({rows[-1]['sec']}초)")
        res[key] = {"name": t["name"], "n_features": len(cols), "rows": rows,
                    "lasso": ({**_lasso_pick(X, y, w, cols), "stability": stab} if "lasso" in models else None)}
    return res


def run(models=None, settings=("same", "allfeat")):
    """비교 실행 → 결과 dict (그리고 OUT 파일에 저장)"""
    from . import dataset
    models = list(models or MODELS)
    log = []
    t0 = time.time()
    df, info, blog = dataset.build()
    df = df.reset_index(drop=True)
    real = (df["source"] == "real").to_numpy()
    n_real = int(real.sum())
    out = {"made_at": dt.datetime.now().isoformat(timespec="seconds"), "n_real": n_real,
           "n_virtual": int((~real).sum()), "real_weight": info.get("real_weight"),
           "min_real": MIN_REAL_FOR_PERF, "models": {k: {"name": v[0], "kind": v[2]} for k, v in MODELS.items()},
           "settings": {}}
    if n_real < MIN_REAL_FOR_PERF:
        out["status"] = f"측정 전 (실제 {n_real}명 · {MIN_REAL_FOR_PERF}명부터 실제 데이터로만 잽니다)"
        _save(out)
        return out
    adjust = [c for c, _, _ in ADJUST]
    if "same" in settings:
        log.append(f"[A] 지금 모델과 같은 조건: 가상 {int((~real).sum())}명 + 실제 {n_real}명 (실제 무게 ×{info.get('real_weight')})")
        out["settings"]["same"] = {
            "title": "지금 모델과 같은 조건", "desc": f"주요 지표 + 보정 변수 · 가상 {int((~real).sum())}명 + 실제 {n_real}명으로 학습 "
                                              f"(실제 무게 ×{info.get('real_weight'):g}) · 실제 {n_real}명 LOOCV",
            "targets": _run_setting(df, real, lambda t: [c for c, _, _ in feature_list(t["groups"])] + adjust,
                                    True, log, models)}
    if "allfeat" in settings:
        feats = json.loads(paths.SYNC_FEATURES.read_text(encoding="utf-8")) if paths.SYNC_FEATURES.exists() else {}
        r = df[real].reset_index(drop=True).copy()
        extra = pd.DataFrame([{k: v for k, v in (feats.get(str(rid)) or {}).items() if FEATURE_RE.match(k)}
                              for rid in r["recordId"]])
        cols = [c for c in extra.columns if pd.to_numeric(extra[c], errors="coerce").notna().mean() >= 0.7
                and pd.to_numeric(extra[c], errors="coerce").std() > 0]
        if cols:
            r = pd.concat([r.drop(columns=[c for c in cols if c in r]), extra[cols].apply(pd.to_numeric, errors="coerce")], axis=1)
            log.append(f"[B] 실제만 · 지표 {len(cols)}개 전체 + 보정 변수: 실제 {len(r)}명")
            out["settings"]["allfeat"] = {
                "title": "실제만 · 지표 전체", "desc": f"원시 기록 지표 {len(cols)}개 전체 + 보정 변수 · 실제 {len(r)}명만 학습 · LOOCV "
                                                  f"(가상에는 이 지표들이 없어 실제만 씀)",
                "targets": _run_setting(r, np.ones(len(r), bool), lambda t: cols + adjust, False, log, models)}
        else:
            log.append("[B] 지표 전체(features.json)를 찾지 못해 건너뜀")
    out["sec"] = round(time.time() - t0, 1)
    out["log"] = log
    _save(out)
    return out


def _plain(v):
    """JSON 으로 쓸 수 있게 (NaN → None, numpy 숫자 → 파이썬 숫자)"""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    return v


def _save(out):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_plain(out), ensure_ascii=False, indent=1), encoding="utf-8")


def load():
    try:
        out = json.loads(OUT.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    # 예전에 저장한 결과도 지금 이름으로 보여 줌 (이름만 바꿔도 다시 비교하지 않아도 되게)
    for s in (out.get("settings") or {}).values():
        for t in (s.get("targets") or {}).values():
            for r in t.get("rows") or []:
                if r.get("key") in MODELS:
                    r["name"] = MODELS[r["key"]][0]
    return out
