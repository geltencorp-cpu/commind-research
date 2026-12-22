"""콤마인드 예측 모델.

행동 지표 + 기본정보(보정)를 넣어 코그메이트 척도(0~50)의 주의·집중력, 기억력을 예측하고,
나이와 두 예측 점수로 뇌 나이를 예측한다.

- 학습 데이터 = 실제(source=real) + 가상. 실제 한 명에 더 큰 무게(weight)를 준다.
- 후보 모델 두 개(규제 선형회귀, XGBoost)를 '한 명씩 빼고 확인(LOOCV)'으로 비교해 오차가 작은 쪽을 고른다.
- **성능(r, 평균 오차, 등급 일치)은 실제 데이터의 LOOCV 로만** 잰다: 실제 한 명을 빼고(가상 + 나머지 실제로) 학습한
  모델이 그 사람을 얼마나 맞히는지. 실제가 MIN_REAL_FOR_PERF 명보다 적으면 '측정 전'이고,
  가상으로 잰 숫자는 성능(perf)으로 남기지 않는다. 단, 실제가 0명인 '모의 연구'(가상만 학습)일 때는
  가상 LOOCV 값을 'mock' 칸에 "모의 연구 – 가상 데이터" 표시와 함께 따로 남긴다 (보고서의 모의 연구용, 실제 성능 아님).
- 뇌 나이는 학습에 쓰지 않은 사람 기준의 예측 점수(교차검증 예측)로 학습해 과대평가를 막는다.
- 한 사람의 예측마다 '어떤 지표가 점수를 올리고 내렸는지'(기여도)를 함께 돌려준다.
"""
import datetime as dt
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from .config import ADJUST, BRAIN_AGE_COL, MIN_REAL_FOR_PERF, TARGETS, feature_list, grade

MOCK_LABEL = "모의 연구 – 가상 데이터"
N_JOBS = int(os.environ.get("COMMIND_TRAIN_JOBS", "4"))

XGB_PARAMS = dict(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=3, random_state=7, n_jobs=1)


class _Linear:
    """표준화 + 규제 선형회귀. 기여도 = 가중치 × (값 - 평균)"""

    name = "릿지 (규제 선형회귀)"   # 라쏘·엘라스틱넷도 규제 선형회귀라 이름으로 구분

    def fit(self, X, y, w=None):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.m = Ridge(alpha=1.0).fit((X - self.mu) / self.sd, y, sample_weight=w)
        return self

    def predict(self, X):
        return self.m.predict((X - self.mu) / self.sd)

    def contribs(self, X):
        return self.m.coef_ * (X - self.mu) / self.sd

    def importance(self, X):
        return np.abs(self.contribs(X)).mean(0)


class _XGB:
    """XGBoost. 기여도 = 트리 모델이 직접 계산하는 사람별 SHAP 값"""

    name = "XGBoost"

    def fit(self, X, y, w=None):
        self.m = XGBRegressor(**XGB_PARAMS).fit(X, y, sample_weight=w)
        return self

    def predict(self, X):
        return self.m.predict(X)

    def contribs(self, X):
        import xgboost as xgb
        c = self.m.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return c[:, :-1]   # 마지막 열은 기준값(평균)

    def importance(self, X):
        return np.abs(self.contribs(X)).mean(0)


CANDIDATES = {"linear": _Linear, "xgboost": _XGB}


def _one_out(cls, X, y, w, i):
    m = np.ones(len(y), bool)
    m[i] = False
    return cls().fit(X[m], y[m], None if w is None else w[m]).predict(X[i:i + 1])[0]


def _loocv(cls, X, y, w=None):
    """한 명씩 빼고 학습해 그 사람을 예측 (모든 줄)"""
    if len(y) < 60 or N_JOBS <= 1:
        return np.array([_one_out(cls, X, y, w, i) for i in range(len(y))])
    return np.array(Parallel(n_jobs=N_JOBS)(delayed(_one_out)(cls, X, y, w, i) for i in range(len(y))))


def _wkappa(a, b, cats=("C", "B", "A")):
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[idx[x], idx[y]] += 1
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    return float(1 - (w * o).sum() / (w * e).sum()) if (w * e).sum() else float("nan")


def _metrics(y, p, graded=True):
    out = {"n": int(len(y)), "r": float(np.corrcoef(y, p)[0, 1]), "mae": float(np.mean(np.abs(p - y))),
           "bias": float(np.mean(p - y))}
    d = p - y
    out["loa"] = [float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1))]
    if graded:
        gy, gp = [grade(v) for v in y], [grade(v) for v in p]
        out["grade_agree"] = float(np.mean([a == b for a, b in zip(gy, gp)]))
        out["kappa"] = _wkappa(gy, gp)
        # 코그메이트 등급 C(15점 미만) = 관심이 필요한 분. AI 도 C 로 보면 '선별됨'
        tp = sum(a == "C" and b == "C" for a, b in zip(gy, gp))
        fn = sum(a == "C" and b != "C" for a, b in zip(gy, gp))
        tn = sum(a != "C" and b != "C" for a, b in zip(gy, gp))
        fp = sum(a != "C" and b == "C" for a, b in zip(gy, gp))
        out["c_counts"] = {"tp": tp, "fn": fn, "tn": tn, "fp": fp}
        out["sens_c"] = tp / (tp + fn) if tp + fn else None   # 민감도: 코그메이트 C 중 AI 도 C
        out["spec_c"] = tn / (tn + fp) if tn + fp else None   # 특이도: 코그메이트 C 아님 중 AI 도 C 아님
    return out


class CommindModel:
    def fit(self, df: pd.DataFrame, source: str | None = None, note: str = ""):
        """df: 학습 표. 'source'(real/virtual_gen/virtual_sheet), 'weight', 'uid' 칸이 있으면 씀.
        source 인자는 옛 방식(표 전체가 한 종류) 호환용"""
        df = df.reset_index(drop=True)
        if "source" not in df:
            df = df.assign(source="real" if source == "real" else "virtual_gen")
        if "weight" not in df:
            df = df.assign(weight=1.0)
        ids = (df["uid"] if "uid" in df else df["participantCode"]).astype(str)
        real = (df["source"] == "real").to_numpy()
        w = df["weight"].astype(float).to_numpy()
        n_real, n_all = int(real.sum()), int(len(df))
        perf_ok = n_real >= MIN_REAL_FOR_PERF
        self.adjust = [c for c, _, _ in ADJUST]
        self.parts, self.cols, self.medians, self.ref = {}, {}, {}, {}
        self.oof = {"id": ids.tolist(), "real": real.tolist()}
        n_vs = int((df["source"] == "virtual_sheet").sum())
        card = {"source": "virtual" if n_real == 0 else ("real" if n_real == n_all else "mixed"),
                "note": note, "n": n_all, "n_real": n_real, "n_virtual": n_all - n_real,
                "n_virtual_gen": n_all - n_real - n_vs, "n_virtual_sheet": n_vs,
                "real_weight": float(w[real][0]) if n_real else None,
                "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
                "perf_measured": perf_ok,
                "perf_status": (f"실제 {n_real}명 · 한 명씩 빼고 확인(LOOCV)" if perf_ok else
                                f"측정 전 (실제 {n_real}명 · {MIN_REAL_FOR_PERF}명부터 실제 데이터로만 잽니다)"),
                "targets": {}}
        for key, t in TARGETS.items():
            feats = [c for c, _, _ in feature_list(t["groups"])] + self.adjust
            X = df[feats].astype(float)
            self.medians[key] = X.median()
            X = X.fillna(self.medians[key]).fillna(0).to_numpy()
            y = df[t["col"]].astype(float).to_numpy()
            tried = {name: _loocv(cls, X, y, w) for name, cls in CANDIDATES.items()}
            if perf_ok:   # 실제 사람을 얼마나 맞히는지로 고름
                err = {k: float(np.mean(np.abs(p[real] - y[real]))) for k, p in tried.items()}
                basis = "실제 데이터 LOOCV 오차"
            else:         # 내부 비교 (가중 오차). 성능이 아니므로 카드에 숫자를 남기지 않음
                err = {k: float(np.average(np.abs(p - y), weights=w)) for k, p in tried.items()}
                basis = "가상 포함 내부 비교 (성능 아님)"
            best = min(err, key=err.get)
            self.parts[key] = CANDIDATES[best]().fit(X, y, w)
            self.cols[key] = feats
            self.oof[key] = tried[best]
            self.oof[t["col"]] = y
            # 지표 분포 (또래 대비 백분위 계산용)
            self.ref[key] = {c: np.sort(df[c].dropna().astype(float).to_numpy()) for c in feats}
            imp = self.parts[key].importance(X)
            tc = {"name": t["name"], "chosen": best, "chosen_name": CANDIDATES[best].name, "chosen_by": basis,
                  "perf": _metrics(y[real], tried[best][real]) if perf_ok else None,
                  "importance": sorted([[c, float(v)] for c, v in zip(feats, imp)], key=lambda x: -x[1])}
            if perf_ok:
                tc["compare"] = {k: _metrics(y[real], p[real]) for k, p in tried.items()}
            elif n_real == 0:
                tc["mock"] = {"label": MOCK_LABEL, "compare": {k: _metrics(y, p) for k, p in tried.items()}}
            card["targets"][key] = tc
        # 뇌 나이: 나이 + 교차검증 예측 점수 두 개 (학습에 쓰지 않은 사람 기준의 점수로 학습)
        has = (df[BRAIN_AGE_COL].notna() & df["pf_age"].notna()).to_numpy() if BRAIN_AGE_COL in df else np.zeros(n_all, bool)
        if has.sum() >= 5:
            A = np.column_stack([df["pf_age"].astype(float), self.oof["attention"], self.oof["memory"]])[has]
            yb = df[BRAIN_AGE_COL].astype(float).to_numpy()[has]
            wb, rb = w[has], real[has]
            pb = _loocv(_Linear, A, yb, wb)
            self.brain = _Linear().fit(A, yb, wb)
            full_p, full_y = np.full(n_all, np.nan), np.full(n_all, np.nan)
            full_p[has], full_y[has] = pb, yb
            self.oof["brain_age"], self.oof[BRAIN_AGE_COL] = full_p, full_y
            ok_b = int(rb.sum()) >= MIN_REAL_FOR_PERF
            tb = {"name": "뇌 나이", "chosen": "linear", "chosen_name": "선형회귀 (나이 + 두 점수)",
                  "perf": _metrics(yb[rb], pb[rb], graded=False) if ok_b else None}
            if ok_b:
                p0 = _loocv(_Linear, A[:, :1], yb, wb)
                tb["age_only_mae"] = float(np.mean(np.abs(p0[rb] - yb[rb])))
            elif n_real == 0:
                p0 = _loocv(_Linear, A[:, :1], yb, wb)
                tb["mock"] = {"label": MOCK_LABEL, "perf": _metrics(yb, pb, graded=False),
                              "age_only_mae": float(np.mean(np.abs(p0 - yb)))}
            card["targets"]["brain_age"] = tb
        else:
            self.brain = None
        self.card = card
        return self

    # ---------------------------------------------------------- 예측
    def _percentile(self, key, col, v):
        ref = self.ref[key].get(col)
        if ref is None or not len(ref) or v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return float(np.searchsorted(ref, v, side="right") / len(ref) * 100)

    def predict(self, feats: dict) -> dict:
        out = {}
        labels = {c: (lab, worse) for t in TARGETS.values() for c, lab, worse in feature_list(t["groups"])}
        labels.update({c: (lab, worse) for c, lab, worse in ADJUST})
        for key, t in TARGETS.items():
            cols = self.cols[key]
            raw = {c: feats.get(c) for c in cols}
            missing = [c for c, v in raw.items() if v is None or v == "" or (isinstance(v, float) and np.isnan(v))]
            x = pd.Series({c: (np.nan if c in missing else float(raw[c])) for c in cols}).fillna(self.medians[key]).fillna(0)
            X = x.to_numpy()[None, :]
            score = float(np.clip(self.parts[key].predict(X)[0], 0, 50))
            con = self.parts[key].contribs(X)[0]
            group_of = {c: g for g, fs in t["groups"].items() for c, _, _ in fs}
            items = []
            for c, v, k in zip(cols, X[0], con):
                items.append({"col": c, "label": labels[c][0], "group": group_of.get(c, "보정"),
                              "value": None if c in missing else float(v), "missing": c in missing,
                              "contribution": float(k),
                              "percentile": None if c in missing else self._percentile(key, c, float(v))})
            items.sort(key=lambda d: -abs(d["contribution"]))
            by_group = {}
            for d in items:
                by_group[d["group"]] = by_group.get(d["group"], 0.0) + d["contribution"]
            out[key] = {"name": t["name"], "score": round(score, 1), "grade": grade(score),
                        "factors": items, "group_effect": {g: round(v, 2) for g, v in by_group.items()},
                        "missing": missing}
        if self.brain is not None and feats.get("pf_age") not in (None, ""):
            A = np.array([[float(feats["pf_age"]), out["attention"]["score"], out["memory"]["score"]]])
            out["brain_age"] = {"name": "뇌 나이", "score": round(float(self.brain.predict(A)[0]), 1),
                                "age": float(feats["pf_age"])}
        return out

    def oof_for(self, pid: str):
        """학습에 쓴 사람이면, 그 사람을 빼고 학습한 모델의 예측(교차검증 예측)을 돌려줌"""
        ids = self.oof["id"]
        if pid not in ids:
            return None
        i = ids.index(pid)
        res = {}
        for key, t in TARGETS.items():
            res[key] = {"pred": round(float(self.oof[key][i]), 1), "actual": float(self.oof[t["col"]][i])}
        if "brain_age" in self.oof and not np.isnan(self.oof["brain_age"][i]):
            res["brain_age"] = {"pred": round(float(self.oof["brain_age"][i]), 1), "actual": float(self.oof[BRAIN_AGE_COL][i])}
        return res
