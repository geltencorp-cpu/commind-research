"""모델 버전 관리: 학습할 때마다 models/versions/ 에 버전별 모델 보관 + models/history.json 기록.

새 버전은 '실제 데이터가 늘었을 때만' 만듭니다 (처음 한 번, 또는 force 는 예외).
지금 쓰는 모델은 models/commind.joblib (서버는 이 파일이 바뀌면 알아서 다시 읽음).
"""
import datetime as dt
import fcntl
import json
import os
import shutil

import joblib

from . import dataset, paths
from .model import CommindModel


def load_history() -> list:
    try:
        return json.loads(paths.HISTORY.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _write_json(p, obj):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _perf(card):
    out = {}
    for k, t in card["targets"].items():
        if t.get("perf"):
            out[k] = {m: t["perf"][m] for m in ("n", "sens_c", "spec_c", "r", "mae", "grade_agree", "kappa") if m in t["perf"]}
    return out or None


def train_version(force: bool = False, note: str = "", trigger: str = "수동") -> dict:
    """새 버전 학습. 결과: made(새 버전을 만들었는지), message, entry, log"""
    paths.MODELS.mkdir(parents=True, exist_ok=True)
    paths.VERSIONS.mkdir(parents=True, exist_ok=True)
    lock = open(paths.TRAIN_LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return {"made": False, "message": "이미 다른 곳에서 학습 중이에요. 잠시 뒤에 다시 해 주세요.", "log": []}
    try:
        df, info, log = dataset.build()
        hist = load_history()
        last = hist[-1] if hist else None
        if last and not force and info["n_real"] <= last["n_real"]:
            return {"made": False, "log": log, "info": info,
                    "message": f"실제 데이터가 늘지 않아 새 버전을 만들지 않았어요 (실제 {info['n_real']}명, 지금 모델 v{last['version']})."}
        if len(df) < 10:
            return {"made": False, "log": log, "info": info, "message": f"학습할 사람이 너무 적어요 ({len(df)}명)."}
        m = CommindModel().fit(df, note=note)
        entry = save_version(m, df, trigger, note, info, log)
        return {"made": True, "entry": entry, "log": log, "info": info,
                "message": f"새 버전 v{entry['version']}: 가상 {entry['n_virtual']}명 + 실제 {entry['n_real']}명"}
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def save_version(m, df, trigger, note="", info=None, log=None) -> dict:
    """학습한 모델을 새 버전으로 보관하고 지금 모델로 바꿈, history.json 에 기록"""
    paths.VERSIONS.mkdir(parents=True, exist_ok=True)
    hist = load_history()
    last = hist[-1] if hist else None
    if not hist and paths.CURRENT_MODEL.exists():
        # 기록을 시작하기 전의 모델도 버리지 않고 보관
        shutil.copy2(paths.CURRENT_MODEL, paths.VERSIONS / "commind_before_history.joblib")
    v = (last["version"] if last else 0) + 1
    m.card["version"] = v
    fname = f"commind_v{v:03d}.joblib"
    joblib.dump({"model": m, "table": df}, paths.VERSIONS / fname)
    tmp = paths.CURRENT_MODEL.with_suffix(".joblib.tmp")
    shutil.copy2(paths.VERSIONS / fname, tmp)
    os.replace(tmp, paths.CURRENT_MODEL)
    _write_json(paths.CURRENT_CARD, m.card)
    c = m.card
    entry = {"version": v, "trained_at": c["trained_at"], "date": dt.datetime.now().strftime("%Y-%m-%d"),
             "trigger": trigger, "note": note, "file": fname,
             "n_virtual": c["n_virtual"], "n_virtual_gen": c["n_virtual_gen"], "n_virtual_sheet": c["n_virtual_sheet"],
             "n_real": c["n_real"], "real_only": bool((info or {}).get("real_only", c["n_virtual"] == 0)),
             "real_weight": c.get("real_weight"), "perf_status": c["perf_status"], "perf": _perf(c),
             "chosen": {k: t["chosen_name"] for k, t in c["targets"].items()}, "log": log or []}
    hist.append(entry)
    _write_json(paths.HISTORY, hist)
    return entry
