"""학습 데이터 만들기: 실제(source=real) + 가상(생성 virtual_gen, 시트 virtual_sheet).

- 실제: 동기화로 받은 시트 기록 + 원시 기록 지표 (원시 기록이 아직 없으면 시트 칸으로 계산)
  빼는 것: 참여번호 없음·T로 시작(진행자 시험), 코그메이트 없음·집중력 0(검사 미완료), 지정 기록ID, 같은 사람 재검사
- 가상(생성): make_virtual_training.py (모의 연구 – 가상 데이터)
- 가상(시트): server/data/commind-research.xlsx (시트1) 이 있으면. 원시 기록이 없어 시트 칸 → 지표 변환기로 계산
  빼는 것: 지정 기록ID, 코그메이트 집중력이 비었거나 0, 코그메이트 기억력 없음, 실제 데이터에 이미 있는 기록ID
- 실제 한 명 무게 = REAL_WEIGHT, 실제가 REAL_ONLY_AT 명 이상이면 가상은 모두 뺌
"""
import json

import numpy as np
import pandas as pd

from .config import (ADJUST, BRAIN_AGE_COL, EXCLUDE_RECORD_IDS, REAL_ONLY_AT, REAL_WEIGHT, RULE_ABILITIES,
                     TARGETS, feature_list, is_test_code)
from . import paths, sheet

CG = ["cg_attention", "cg_memory", BRAIN_AGE_COL]


def model_columns():
    cols = [c for c, _, _ in ADJUST]
    for t in TARGETS.values():
        cols += [c for c, _, _ in feature_list(t["groups"])]
    cols += [c for c, _ in RULE_ABILITIES] + CG
    return list(dict.fromkeys(cols))


def _read_json(p, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def clean_real(d: pd.DataFrame, log: list) -> pd.DataFrame:
    """실제 기록에서 학습에 못 쓰는 줄 빼기 (build_training.py 와 동기화가 같은 기준을 씀).
    d 에는 participantCode, recordId, cg_attention, cg_memory, (검사시작 또는 isoTime) 칸이 있어야 함"""
    d = d.copy()
    d["participantCode"] = d["participantCode"].fillna("").astype(str).str.strip()
    n0 = len(d)
    d = d[(d["participantCode"] != "") & (d["participantCode"].str.lower() != "nan")]
    d = d[~d["participantCode"].map(is_test_code)]
    log.append(f"참여번호 없음·T로 시작(시험) 제외 {n0 - len(d)}")
    n0 = len(d)
    d = d[~d["recordId"].astype(str).isin(EXCLUDE_RECORD_IDS)]
    if n0 - len(d):
        log.append(f"지정 기록ID 제외 {n0 - len(d)}")
    for c in CG:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    n0 = len(d)
    d = d[d["cg_attention"].notna() & d["cg_memory"].notna() & (d["cg_attention"] > 0)]
    log.append(f"코그메이트 없음·집중력 0 제외 {n0 - len(d)}")
    n0 = len(d)
    order = "검사시작" if "검사시작" in d else ("isoTime" if "isoTime" in d else None)
    if order:
        d = d.sort_values(order, na_position="last")
    d = d.drop_duplicates("participantCode", keep="first")
    log.append(f"같은 사람 재검사 제외 {n0 - len(d)}")
    return d


def real(log: list) -> pd.DataFrame:
    rows = _read_json(paths.SYNC_ROWS, [])
    feats = _read_json(paths.SYNC_FEATURES, {})
    if not rows:
        log.append("실제: 동기화된 기록 없음")
        return pd.DataFrame()
    out, from_sheet = [], 0
    for r in rows:
        rid = str(r.get("recordId") or "")
        if not rid:
            continue
        f = feats.get(rid)
        if f is None:
            f = sheet.features_from_sheet(r)
            from_sheet += 1
        rec = {c: f.get(c) for c in model_columns() if c not in CG}
        # 기본정보·규칙 점수는 시트 값이 있으면 시트 값 (진행자가 고친 값이 반영되게)
        for c in [c for c, _, _ in ADJUST] + [c for c, _ in RULE_ABILITIES]:
            v = sheet.num(r.get(c))
            if not np.isnan(v):
                rec[c] = v
        rec.update({"recordId": rid, "participantCode": r.get("participantCode"),
                    "isoTime": str(r.get("isoTime") or r.get("timestamp") or ""),
                    **{c: r.get(c) for c in CG}})
        out.append(rec)
    if not out:
        log.append("실제: 기록ID 있는 줄 없음")
        return pd.DataFrame()
    d = pd.DataFrame(out)
    log.append(f"실제: 시트 기록 {len(d)}줄 (원시 기록 없이 시트 칸으로 계산 {from_sheet})")
    d = clean_real(d, log)
    d["source"] = "real"
    d["uid"] = d["participantCode"]
    return d


def virtual_gen(log: list) -> pd.DataFrame:
    if paths.VIRTUAL_CSV.exists():
        d = pd.read_csv(paths.VIRTUAL_CSV, dtype={"participantCode": str})
    else:
        import sys
        sys.path.insert(0, str(paths.SERVER))
        import make_virtual_training   # server/ 폴더의 생성기
        d = make_virtual_training.make(100, 20261124)
        paths.VIRTUAL_CSV.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(paths.VIRTUAL_CSV, index=False, encoding="utf-8-sig")
    d["source"] = "virtual_gen"
    d["uid"] = d["participantCode"].astype(str)
    d["recordId"] = ""
    log.append(f"가상(생성): {len(d)}명")
    return d


def virtual_sheet(log: list, real_ids: set) -> pd.DataFrame:
    p = paths.SHEET_XLSX
    if not p.exists():
        log.append(f"가상(시트): {p.name} 없음 → 건너뜀")
        return pd.DataFrame()
    s = sheet.read_xlsx(p)
    if "recordId" not in s:
        log.append("가상(시트): '기록ID' 칸을 찾지 못해 건너뜀")
        return pd.DataFrame()
    s["recordId"] = s["recordId"].fillna("").astype(str).str.strip()
    s = s[s["recordId"] != ""]
    n0 = len(s)
    s = s[~s["recordId"].isin(EXCLUDE_RECORD_IDS)]
    n_ex = n0 - len(s)
    att = s["cg_attention"].map(sheet.num) if "cg_attention" in s else pd.Series(np.nan, index=s.index)
    mem = s["cg_memory"].map(sheet.num) if "cg_memory" in s else pd.Series(np.nan, index=s.index)
    n0 = len(s)
    s = s[att.notna() & (att > 0) & mem.notna()]
    n_cg = n0 - len(s)
    n0 = len(s)
    s = s[~s["recordId"].isin(real_ids)]
    n_dup = n0 - len(s)
    out = []
    for r in s.to_dict("records"):
        f = sheet.features_from_sheet(r)
        f.update({"recordId": r["recordId"], "participantCode": str(r.get("participantCode") or ""),
                  "uid": "시트-" + r["recordId"], **{c: sheet.num(r.get(c)) for c in CG}})
        out.append(f)
    d = pd.DataFrame(out)
    log.append(f"가상(시트): {len(d)}명 (지정 기록ID 제외 {n_ex}, 코그메이트 집중력 빈칸·0 제외 {n_cg}, 실제와 겹침 제외 {n_dup})")
    if len(d):
        d["source"] = "virtual_sheet"
    return d


def build():
    """학습 표, 요약, 기록(log) 돌려줌"""
    log = []
    r = real(log)
    real_ids = set(r["recordId"]) if len(r) else set()
    parts = [r] if len(r) else []
    n_real = len(r)
    vg, vs = pd.DataFrame(), pd.DataFrame()
    real_only = n_real >= REAL_ONLY_AT
    if real_only:
        log.append(f"실제 {n_real}명 ≥ {REAL_ONLY_AT}명 → 가상 데이터 자동 제외")
    else:
        vg = virtual_gen(log)
        vs = virtual_sheet(log, real_ids)
        parts += [x for x in (vg, vs) if len(x)]
    cols = ["uid", "participantCode", "recordId", "source"] + model_columns()
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    for c in cols:
        if c not in df:
            df[c] = np.nan
    df = df[cols].copy()
    df["participantCode"] = df["participantCode"].fillna("").astype(str)
    df["uid"] = df["uid"].astype(str)
    for c in model_columns():
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["weight"] = np.where(df["source"] == "real", REAL_WEIGHT, 1.0)
    info = {"n_real": int(n_real), "n_virtual_gen": int(len(vg)), "n_virtual_sheet": int(len(vs)),
            "n_virtual": int(len(vg) + len(vs)), "real_only": bool(real_only), "real_weight": REAL_WEIGHT}
    return df, info, log
