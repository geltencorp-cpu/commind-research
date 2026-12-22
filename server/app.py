"""콤마인드 AI 서버 (우리 서버에서만 동작, 올린 파일은 저장하지 않음)

    uvicorn app:app --host 0.0.0.0 --port 8000

GET  /                        시연 화면
GET  /api/health              모델(버전, 가상 ○명 + 실제 ○명)·올라마·동기화 상태
GET  /api/model               모델 카드 (학습 데이터, 선택 모델, 성능: 실제 데이터 LOOCV 로만)
GET  /api/history             AI 모델 업데이트 기록 (models/history.json)
POST /api/model/update        지금 다시 학습 (실제 데이터가 늘었을 때만 새 버전)
GET  /api/model/update        다시 학습 진행 상태
GET  /dashboard                콤마인드 vs 코그메이트 비교 대시보드
GET  /api/compare?kind=real   비교 결과 (real: 실제 참여자 / virtual: 가상 시연, '모의 연구 – 가상 데이터')
GET  /models                  여러 모델 비교 화면 (라쏘 포함, AutoML 방식)
GET  /api/model_compare       여러 모델 비교 결과 (실제 데이터 LOOCV, 모델별 숫자만)
POST /api/model_compare/run   여러 모델 비교 다시 실행 (몇 분, 지금 모델은 바꾸지 않음)
GET  /api/oof                 실제 참여자의 교차검증 예측 vs 코그메이트 (산점도)
GET  /api/people              학습 데이터 참여자 목록 (가상/실제 표시)
POST /api/score/person/{id}   학습 데이터의 한 사람 결과 (그 사람을 빼고 학습한 교차검증 예측 포함)
GET  /api/records             현장 기록 (자동 동기화) 목록 + 지금 모델의 예측
POST /api/score/record/{id}   현장 기록 한 건 예측 + 리포트
POST /api/score/raw           앱 원시 기록 파일(JSON)을 올려 바로 예측 + 리포트

접속 비밀번호: server/.env 의 COMMIND_PASSWORD (CLAUDE.md 원칙 8).
정해 두면 모든 화면에 비밀번호를 묻고, 정하지 않으면 실제 어르신 기록은 화면에 내보내지 않습니다.
"""
import base64
import secrets
import threading
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from commind_ai import envfile, paths, records, report, versions
from commind_ai.config import RULE_ABILITIES, grade
from commind_ai.features import from_raw_bytes

HERE = Path(__file__).parent
app = FastAPI(title="COMMIND AI", docs_url="/docs")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


# ---------------------------------------------------------- 모델 (파일이 바뀌면 다시 읽음)
_M = {"mtime": None, "model": None, "table": None}
_M_LOCK = threading.Lock()


def _rename_card(card):
    """예전에 학습한 모델 카드의 모델 이름을 지금 이름으로 (예: '규제 선형회귀' → '릿지 (규제 선형회귀)')"""
    from commind_ai.config import TARGETS
    from commind_ai.model import CANDIDATES
    for k, t in (card.get("targets") or {}).items():
        if k in TARGETS and t.get("chosen") in CANDIDATES:   # 뇌 나이(나이 + 두 점수)는 그대로
            t["chosen_name"] = CANDIDATES[t["chosen"]].name


def M():
    st = paths.CURRENT_MODEL.stat().st_mtime
    if _M["mtime"] != st:
        with _M_LOCK:
            if _M["mtime"] != st:
                b = joblib.load(paths.CURRENT_MODEL)
                _rename_card(b["model"].card)
                _M.update(model=b["model"], table=b["table"], mtime=st, preds={})
    return _M["model"], _M["table"]


M()


def model_info(m=None):
    m = m or M()[0]
    c = m.card
    n_real = c.get("n_real", c["n"] if c.get("source") == "real" else 0)
    return {"version": c.get("version"), "source": c.get("source"), "n": c["n"], "n_real": n_real,
            "n_virtual": c.get("n_virtual", c["n"] - n_real), "n_virtual_gen": c.get("n_virtual_gen"),
            "n_virtual_sheet": c.get("n_virtual_sheet"), "trained_at": c["trained_at"],
            "perf_status": c.get("perf_status", "측정 전")}


# ---------------------------------------------------------- 접속 비밀번호
_PW = {"mtime": None, "value": ""}


def password() -> str:
    try:
        mt = paths.ENV_FILE.stat().st_mtime
    except FileNotFoundError:
        mt = None
    if _PW["mtime"] != mt:
        _PW.update(mtime=mt, value=envfile.get("COMMIND_PASSWORD"))
    return _PW["value"]


def real_allowed() -> bool:
    """비밀번호가 걸려 있을 때만 실제 어르신 기록을 화면에 보냄"""
    return bool(password())


@app.middleware("http")
async def guard(request: Request, call_next):
    pw = password()
    if pw:
        ok = False
        h = request.headers.get("authorization", "")
        if h.lower().startswith("basic "):
            try:
                _, _, given = base64.b64decode(h[6:]).decode("utf-8").partition(":")
                ok = secrets.compare_digest(given.encode(), pw.encode())
            except Exception:
                ok = False
        if not ok:
            return Response("비밀번호가 필요합니다", status_code=401,
                            headers={"WWW-Authenticate": 'Basic realm="COMMIND", charset="UTF-8"'})
    return await call_next(request)


# ---------------------------------------------------------- 공통
def _clean(v):
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _rules(src: dict) -> dict:
    out = {}
    for col, name in RULE_ABILITIES:
        v = src.get(col)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if not np.isnan(v):
            out[name] = round(v)
    return out


def _result(feats: dict, summary: dict, name: str, with_report: bool, cv=None):
    model, _ = M()
    pred = model.predict(feats)
    if cv:
        # 학습에 쓴 사람은 '그 사람을 빼고 학습한 모델'의 예측을 점수로 씀 (화면·리포트 모두)
        for k, v in cv.items():
            if k in pred:
                pred[k]["score"] = v["pred"]
                if k != "brain_age":
                    pred[k]["grade"] = grade(v["pred"])
    rules = _rules(summary)
    res = {"prediction": pred, "rules": rules, "cv": cv, "source": model.card["source"], "model_info": model_info(model)}
    if with_report:
        f = report.facts(pred, rules, name)
        res["report"] = report.write(f)
    return _clean(res)


def _table_rows():
    _, table = M()
    t = table
    if "source" not in t:
        t = t.assign(source="real" if M()[0].card["source"] == "real" else "virtual_gen")
    if "uid" not in t:
        t = t.assign(uid=t["participantCode"].astype(str))
    if not real_allowed():
        t = t[t["source"] != "real"]
    return t


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/dashboard")
def dashboard():
    return FileResponse(HERE / "static" / "dashboard.html")


@app.get("/api/compare")
def compare(kind: str = "real"):
    """콤마인드(AI 예측) vs 코그메이트 비교.
    예측은 모두 '그 사람을 빼고 학습한 모델'의 값(LOOCV)이라 학습에 쓴 사람도 공정하게 비교됨.
    kind=real: 실제 참여자 (비밀번호가 걸려 있을 때만, 10명 이상일 때 성능으로 표시)
    kind=virtual: 가상 참여자 시연 (모의 연구 – 가상 데이터. 성능이 아니라 화면 시연용)"""
    from commind_ai.config import MIN_REAL_FOR_PERF, TARGETS
    from commind_ai.model import _metrics
    model, table = M()
    o = model.oof
    n_all = len(o["id"])
    real = np.array(o.get("real", [model.card["source"] == "real"] * n_all), bool)
    out = {"kind": kind, "model": model_info(model), "min_real": MIN_REAL_FOR_PERF,
           "history": [{k: e.get(k) for k in ("version", "date", "n_virtual", "n_real", "perf")} for e in versions.load_history()]}
    if kind == "real":
        if not real_allowed():
            return {**out, "locked": True, "n": int(real.sum()),
                    "message": "접속 비밀번호(server/.env 의 COMMIND_PASSWORD)를 정하면 실제 비교가 보입니다."}
        mask = real
    else:
        mask = ~real
    n = int(mask.sum())
    out.update({"locked": False, "n": n})
    if kind == "real" and n < MIN_REAL_FOR_PERF:
        out["status"] = f"측정 전 (실제 {n}명 · {MIN_REAL_FOR_PERF}명부터)"
    tbl = table.reset_index(drop=True)
    if len(tbl) != n_all:
        tbl = None
    idx = np.where(mask)[0]
    people = []
    for i in idx:
        r = {"id": o["id"][i]}
        if tbl is not None:
            r["code"] = str(tbl.loc[i, "participantCode"]) if "participantCode" in tbl else r["id"]
            r["age"] = tbl.loc[i, "pf_age"] if "pf_age" in tbl else None
        people.append(r)
    targets = {}
    keys = list(TARGETS) + (["brain_age"] if "brain_age" in o else [])
    for key in keys:
        col = TARGETS[key]["col"] if key in TARGETS else "cg_brainAge"
        name = TARGETS[key]["name"] if key in TARGETS else "뇌 나이"
        y = np.asarray(o[col], float)[mask]
        p = np.asarray(o[key], float)[mask]
        ok = ~(np.isnan(y) | np.isnan(p))
        graded = key in TARGETS
        t = {"name": name, "graded": graded, "n": int(ok.sum()),
             "actual": [float(v) if not np.isnan(v) else None for v in y],
             "pred": [round(float(v), 1) if not np.isnan(v) else None for v in p]}
        if ok.sum() >= 3 and (kind != "real" or ok.sum() >= MIN_REAL_FOR_PERF):
            t["metrics"] = _metrics(y[ok], p[ok], graded=graded)
            if graded:
                cats = ["A", "B", "C"]
                cm = [[0] * 3 for _ in cats]
                for a, b in zip(y[ok], p[ok]):
                    cm[cats.index(grade(a))][cats.index(grade(b))] += 1
                t["confusion"] = cm
        if key in model.card["targets"]:
            t["importance"] = (model.card["targets"][key].get("importance") or [])[:8]
            t["chosen_name"] = model.card["targets"][key].get("chosen_name")
        targets[key] = t
    out["targets"] = targets
    out["people"] = people
    out["labels"] = _labels()
    return _clean(out)


@app.get("/api/health")
def health():
    return {"model": model_info(), "ollama": report.ollama_ok(),
            "sync": records.read_json(paths.SYNC_STATUS, {"ok": False, "message": "아직 동기화한 적 없음"}),
            "real_allowed": real_allowed()}


def _labels():
    from commind_ai.config import ADJUST, TARGETS, feature_list
    lab = {c: f"{c.split('_')[0]} {name}" for t in TARGETS.values() for c, name, _ in feature_list(t["groups"])}
    lab.update({c: f"{name} (보정)" for c, name, _ in ADJUST})
    return lab


@app.get("/api/model")
def model_card():
    return _clean({**M()[0].card, "labels": _labels()})


@app.get("/api/history")
def history():
    h = versions.load_history()
    for e in h:
        e.pop("log", None)
    return {"history": h, "current": model_info()}


# ---------------------------------------------------------- 다시 학습 (화면 버튼)
_UPD = {"running": False, "result": None}


def _run_update():
    try:
        r = versions.train_version(trigger="화면 버튼")
        _UPD["result"] = {"made": r["made"], "message": r["message"]}
    except Exception as e:
        _UPD["result"] = {"made": False, "message": f"학습 중 오류: {type(e).__name__}: {e}"}
    finally:
        _UPD["running"] = False


@app.post("/api/model/update")
def model_update():
    if _UPD["running"]:
        return {"running": True, "result": None}
    _UPD.update(running=True, result=None)
    threading.Thread(target=_run_update, daemon=True).start()
    return {"running": True, "result": None}


@app.get("/api/model/update")
def model_update_status():
    return {**_UPD, "current": model_info()}


# ---------------------------------------------------------- 여러 모델 비교 (교수님 피드백: 라쏘 포함 여러 모델)
_CMP = {"running": False, "error": None}


@app.get("/models")
def models_page():
    return FileResponse(HERE / "static" / "models.html")


def _run_compare():
    import warnings
    from commind_ai import compare as cmp
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cmp.run()
        _CMP["error"] = None
    except Exception as e:
        _CMP["error"] = f"{type(e).__name__}: {e}"
    finally:
        _CMP["running"] = False


@app.get("/api/model_compare")
def model_compare():
    """실제 데이터로 잰 숫자라 비밀번호가 걸려 있을 때만 보여 줌 (사람별 값은 없음)"""
    from commind_ai import compare as cmp
    if not real_allowed():
        return {"locked": True, "message": "접속 비밀번호(server/.env 의 COMMIND_PASSWORD)를 정하면 보입니다."}
    return _clean({"locked": False, "running": _CMP["running"], "error": _CMP["error"],
                   "result": cmp.load(), "model": model_info(),
                   "chosen": {k: t.get("chosen") for k, t in M()[0].card.get("targets", {}).items()}})


@app.post("/api/model_compare/run")
def model_compare_run():
    if not real_allowed():
        raise HTTPException(403, "접속 비밀번호를 먼저 정해 주세요")
    if not _CMP["running"]:
        _CMP.update(running=True, error=None)
        threading.Thread(target=_run_compare, daemon=True).start()
    return {"running": True}


# ---------------------------------------------------------- 학습 데이터
@app.get("/api/oof")
def oof():
    """실제 참여자의 교차검증 예측과 코그메이트 점수 (가상으로 잰 결과는 보여 주지 않음)"""
    o = M()[0].oof
    real = np.array(o.get("real", [M()[0].card["source"] == "real"] * len(o["id"])), bool)
    if not real_allowed():
        real[:] = False
    out = {"n_real": int(real.sum())}
    for k in ("attention", "memory", "cg_attention", "cg_memory"):
        out[k] = [float(x) for x in np.asarray(o[k])[real]]
    return out


@app.get("/api/people")
def people():
    cols = ["uid", "participantCode", "source", "pf_age", "cg_attention", "cg_memory", "cg_brainAge"]
    t = _table_rows()
    return _clean(t[[c for c in cols if c in t]].to_dict("records"))


@app.post("/api/score/person/{pid}")
def score_person(pid: str, report_: bool = True):
    t = _table_rows()
    rows = t[t["uid"].astype(str) == pid]
    if rows.empty:
        raise HTTPException(404, "없는 참여자")
    r = rows.iloc[0].to_dict()
    res = _result(r, r, "어르신", report_, cv=M()[0].oof_for(pid))
    res["data_source"] = r.get("source")
    return res


# ---------------------------------------------------------- 현장 기록 (자동 동기화)
def _pred_for(rid, row, feats, saved):
    """지금 모델의 예측 (sync.py 가 저장한 것이 지금 버전이면 그대로, 아니면 계산해 기억해 둠)"""
    model, _ = M()
    ver = model.card.get("version")
    cache = _M.setdefault("preds", {})
    f, from_raw = records.features_for(rid, row, feats)
    key = (rid, from_raw)
    if key in cache:
        return cache[key]
    s = saved.get(rid)
    if s and s.get("version") == ver and ver is not None and s.get("from_raw") == from_raw:
        p = s
    else:
        try:
            p = records.compact(model.predict(f), ver)
            p["from_raw"] = from_raw
        except Exception:
            p = None
    cache[key] = p
    return p


def _real_record_ids(table):
    if "recordId" not in table or "source" not in table:
        return {}
    t = table[table["source"] == "real"]
    return dict(zip(t["recordId"].astype(str), t["uid"].astype(str)))


@app.get("/api/records")
def synced_records():
    rows = records.row_list()
    st = records.read_json(paths.SYNC_STATUS, {"ok": False, "message": "아직 동기화한 적 없음"})
    if not real_allowed():
        return {"locked": True, "count": len(rows), "sync": st,
                "message": "접속 비밀번호(server/.env 의 COMMIND_PASSWORD)를 정하면 현장 기록이 보입니다."}
    model, table = M()
    feats = records.read_json(paths.SYNC_FEATURES, {})
    saved = records.read_json(paths.SYNC_PRED, {})
    trained = _real_record_ids(table)
    out = []
    for r in rows:
        rid = r["recordId"]
        cg = {k: r.get(k) for k in ("cg_attention", "cg_memory", "cg_brainAge") if r.get(k) not in (None, "")}
        out.append({"recordId": rid, "participantCode": r.get("participantCode") or "", "test": records.is_test(r),
                    "at": r.get("isoTime") or r.get("timestamp") or "", "pf_age": r.get("pf_age"),
                    "has_raw": rid in feats, "in_training": rid in trained,
                    "cogmate": cg, "pred": _pred_for(rid, r, feats, saved)})
    out.sort(key=lambda x: str(x["at"]), reverse=True)
    return _clean({"locked": False, "count": len(out), "sync": st, "records": out})


@app.post("/api/score/record/{rid}")
def score_record(rid: str, report_: bool = True):
    if not real_allowed():
        raise HTTPException(403, "접속 비밀번호를 먼저 정해 주세요 (server/.env 의 COMMIND_PASSWORD)")
    row = next((r for r in records.row_list() if r["recordId"] == rid), None)
    if row is None:
        raise HTTPException(404, "없는 기록")
    f, from_raw = records.features_for(rid, row)
    summ = records.summary_for(rid, row)
    model, table = M()
    uid = _real_record_ids(table).get(rid)
    cv = model.oof_for(uid) if uid else None
    res = _result(f, summ, "어르신", report_, cv=cv)
    res.update({"participantCode": row.get("participantCode"), "test": records.is_test(row), "from_raw": from_raw,
                "cogmate": {k: summ.get(k) for k in ("cg_attention", "cg_memory", "cg_brainAge") if summ.get(k) not in (None, "")}})
    return res


@app.post("/api/score/raw")
async def score_raw(file: UploadFile = File(...), report_: bool = True):
    data = await file.read()
    if len(data) > 20_000_000:
        raise HTTPException(413, "파일이 너무 큽니다")
    try:
        x = from_raw_bytes(data)
    except Exception as e:
        raise HTTPException(400, f"원시 기록 파일을 읽지 못했습니다: {type(e).__name__}")
    feats, summ = x["features"], x["summary"]
    res = _result(feats, summ, "어르신", report_)
    res["participantCode"] = summ.get("participantCode") or feats.get("연구참여번호")
    res["cogmate"] = {k: summ.get(k) for k in ("cg_attention", "cg_memory", "cg_brainAge") if summ.get(k) not in (None, "")}
    return res


@app.exception_handler(FileNotFoundError)
def _no_model(request, exc):
    return JSONResponse({"detail": "모델 파일이 없습니다. python3 update_model.py 를 먼저 실행해 주세요."}, status_code=503)
