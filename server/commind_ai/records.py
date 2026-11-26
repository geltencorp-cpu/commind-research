"""동기화로 받은 현장 기록 읽기 (sync.py 와 서버 화면이 같이 씀)"""
import json

import numpy as np

from . import paths, sheet
from .config import is_test_code


def read_json(p, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(p, obj):
    import os
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def clean(v):
    """NaN → None (JSON 저장용)"""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def raw_summary(rid: str) -> dict:
    raw = read_json(paths.RAW / f"{rid}.json", None)
    if not raw:
        return {}
    s = dict((raw.get("extra") or {}).get("summary") or {})
    s.pop("phone", None)
    return s


def features_for(rid: str, row: dict, feats: dict | None = None):
    """(지표, 원시 기록에서 왔는지). 원시 기록이 아직 없으면 시트 칸으로 계산"""
    f = (feats if feats is not None else read_json(paths.SYNC_FEATURES, {})).get(rid)
    if f is not None:
        return f, True
    return clean(sheet.features_from_sheet(row)), False


def summary_for(rid: str, row: dict) -> dict:
    """화면 요약: 원시 기록 요약 + 시트 값(코그메이트 점수는 나중에 입력되므로 시트가 우선)"""
    s = raw_summary(rid)
    s.update(sheet.summary_from_sheet(row))
    return s


def compact(pred: dict, version) -> dict:
    out = {"version": version}
    for k in ("attention", "memory", "brain_age"):
        if k in pred:
            out[k] = {"score": pred[k]["score"], "grade": pred[k].get("grade")}
    return out


def row_list():
    return [r for r in read_json(paths.SYNC_ROWS, []) if r.get("recordId")]


def is_test(row) -> bool:
    return is_test_code(row.get("participantCode"))
