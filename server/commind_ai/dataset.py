"""학습 데이터 만들기: 실제(source=real) + 가상(생성 virtual_gen, 시트 virtual_sheet).

- 실제: 동기화로 받은 시트 기록 + 원시 기록 지표
  먼저 '실제로 인정하는 줄'만 남김 (verify_real): 드라이브 원시 기록이 있고, 기록ID 시각이 저장 시각과 0~60분 안에서 맞는 줄
  빼는 것: 참여번호 없음·T로 시작(진행자 시험), 코그메이트 없음·집중력 0(검사 미완료), 지정 기록ID, 같은 사람 재검사
- 가상(생성): make_virtual_training.py (모의 연구 – 가상 데이터)
- 가상(시트): server/data/commind-research.xlsx (시트1) 이 있으면. 원시 기록이 없어 시트 칸 → 지표 변환기로 계산
  빼는 것: 지정 기록ID, 코그메이트 집중력이 비었거나 0, 코그메이트 기억력 없음, 실제 데이터에 이미 있는 기록ID
- 실제 한 명 무게 = REAL_WEIGHT. 실제가 늘어도 가상은 자동으로 빼지 않음 (CLAUDE.md 원칙 1)
"""
import datetime as dt
import json

import numpy as np
import pandas as pd

from .config import (ADJUST, AUTO_INPUT_UA, BRAIN_AGE_COL, EXCLUDE_RECORD_IDS, REAL_WEIGHT, RECORD_TIME_WINDOW_MIN,
                     REQUIRE_EXTERNAL_VALIDATION_DEFAULT, RULE_ABILITIES, TARGETS, feature_list, is_test_code)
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


def record_id_time(rid) -> dt.datetime | None:
    """기록ID 앞부분(앱이 검사 시작 때 만든 Date.now() 36진수) → UTC 시각. 읽을 수 없으면 None"""
    head = str(rid or "").split("-")[0].strip().lower()
    if not 6 <= len(head) <= 10 or any(c not in "0123456789abcdefghijklmnopqrstuvwxyz" for c in head):
        return None
    ms = int(head, 36)
    if not 1_600_000_000_000 <= ms <= 4_100_000_000_000:   # 2020~2099년 밖이면 시각이 아님
        return None
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc)


def _parse_time(v) -> dt.datetime | None:
    """시트 ISO시각 → UTC 시각 (시간대 표시가 없으면 UTC로 봄, 앱은 toISOString 으로 UTC를 씀)"""
    s = str(v or "").strip()
    if not s or s.lower() == "nan":
        return None
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t.astimezone(dt.timezone.utc)


def raw_device_ua(raw_dir=None) -> dict:
    """기록ID → 원시 기록 device.ua. data/sync/raw_ua.json 에 기억해 두고 새 파일만 읽음"""
    raw_dir = paths.RAW if raw_dir is None else raw_dir
    cache_p = paths.RAW_UA if raw_dir == paths.RAW else None
    cache = _read_json(cache_p, {}) if cache_p else {}
    out, changed = {}, False
    for f in sorted(raw_dir.glob("*.json")) if raw_dir.exists() else []:
        key = f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}"
        if key in cache:
            rid, ua = cache[key]
        else:
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            rid, ua = str(r.get("recordId") or f.stem), str((r.get("device") or {}).get("ua") or "")
            cache[key] = [rid, ua]
            changed = True
        out[rid] = ua
    if cache_p and changed:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return out


def auto_input_ids(raw_dir=None) -> set:
    """원시 기록 device.ua 에 AUTO_INPUT_UA 글자가 있는 기록ID (자동 입력 프로그램 기록)"""
    return {rid for rid, ua in raw_device_ua(raw_dir).items() if any(m in ua for m in AUTO_INPUT_UA)}


def verify_real(d: pd.DataFrame, log: list, raw_ids: set, time_col: str = "isoTime",
                auto_ids: set | None = None) -> pd.DataFrame:
    """실제 데이터로 인정하는 줄만 남김 (CLAUDE.md 원칙 1). 뺀 줄 수와 이유를 log 에 남김.
    - 자동 입력 프로그램 기록 (원시 기록 device.ua 에 AUTO_INPUT_UA) → 뺌 (auto_ids 를 주면 그것, 없으면 data/sync/raw 에서 찾음)
    - 드라이브 원시 기록(JSON)이 없는 줄 → 뺌 (raw_ids = 원시 기록이 있는 기록ID)
    - 기록ID 시각(검사 시작)이 time_col(시트 저장 시각)보다 0~60분 앞서지 않는 줄 → 뺌
      (시각을 읽을 수 없는 기록ID·저장 시각도 맞지 않는 것으로 봄)"""
    lo, hi = RECORD_TIME_WINDOW_MIN
    if auto_ids is None:
        auto_ids = auto_input_ids()
    if auto_ids:
        log.append(f"자동 입력 기록 검사: 원시 기록 중 device.ua 에 {', '.join(AUTO_INPUT_UA)} 가 있는 기록 {len(auto_ids)}건")
    reasons, examples = [], {}
    for _, r in d.iterrows():
        rid = str(r.get("recordId") or "")
        why = []
        if rid in auto_ids:
            why.append(f"자동 입력 기록({', '.join(AUTO_INPUT_UA)})")
        if rid not in raw_ids:
            why.append("원시 기록 없음")
        t_id, t_save = record_id_time(rid), _parse_time(r.get(time_col))
        if t_id is None:
            why.append("기록ID 시각을 읽을 수 없음")
        elif t_save is None:
            why.append("검사 시각 없음")
        else:
            gap = (t_save - t_id).total_seconds() / 60
            if not lo <= gap <= hi:
                why.append(f"기록ID 시각과 검사 시각이 {lo}~{hi}분 밖")
        reasons.append(why)
        for w in why:
            examples.setdefault(w, []).append(rid or "(빈칸)")
    keep = np.array([not w for w in reasons], bool)
    n_out = int((~keep).sum())
    log.append(f"실제 인정 검사: {len(d)}줄 중 {int(keep.sum())}줄 인정, {n_out}줄 학습에서 뺌")
    for w, ids in examples.items():
        ex = ", ".join(ids[:3]) + (" 외" if len(ids) > 3 else "")
        log.append(f"  - {w}: {len(ids)}줄 ({ex})")
    return d[keep]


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


def real_records(log: list) -> pd.DataFrame:
    """동기화된 실제 기록 중 실제 인정 검사·제외 기준을 통과한 줄 (외부 검증 게이트 적용 전)"""
    rows = _read_json(paths.SYNC_ROWS, [])
    feats = _read_json(paths.SYNC_FEATURES, {})
    if not rows:
        log.append("실제: 동기화된 기록 없음")
        return pd.DataFrame()
    out = []
    for r in rows:
        rid = str(r.get("recordId") or "")
        if not rid:
            continue
        f = feats.get(rid) or {}   # 원시 기록이 없으면 verify_real 에서 빠짐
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
    log.append(f"실제: 시트 기록 {len(d)}줄")
    d = verify_real(d, log, raw_ids={str(k) for k in feats})
    d = clean_real(d, log)
    d["source"] = "real"
    d["uid"] = d["participantCode"]
    return d


def validation_required() -> bool:
    """외부 검증을 마친 실제 기록만 재학습에 넣을지 (기본 켬, .env COMMIND_REQUIRE_VALIDATION=0 이면 끔)"""
    from . import envfile
    v = envfile.get("COMMIND_REQUIRE_VALIDATION")
    return REQUIRE_EXTERNAL_VALIDATION_DEFAULT if v == "" else v not in ("0", "false", "False", "no")


def validated_ids() -> dict:
    return _read_json(paths.VALIDATED, {})


def real(log: list) -> pd.DataFrame:
    """재학습에 넣을 실제 기록. 외부 검증 게이트가 켜져 있으면 검증을 마친 기록만"""
    d = real_records(log)
    if not len(d) or not validation_required():
        return d
    done = validated_ids()
    ok = d["recordId"].astype(str).isin(done)
    if (~ok).sum():
        log.append(f"⚠ 경고: 외부 검증을 안 한 실제 기록 {int((~ok).sum())}줄 → 재학습에서 뺌 "
                   f"(먼저 python3 validate_external.py 로 지금 모델로 예측·비교한 뒤 재학습. 원칙 1 ③→④)")
    log.append(f"외부 검증을 마친 실제 기록 {int(ok.sum())}줄 → 재학습에 넣음")
    return d[ok]


def virtual_gen(log: list) -> pd.DataFrame:
    if paths.VIRTUAL_PROFILES.exists():   # 모의 연구 가상 50 (v2 학습 데이터) → v3 = 이것 + 검증한 실제
        d = pd.read_csv(paths.VIRTUAL_PROFILES, dtype={"participantCode": str})
        d["source"], d["uid"], d["recordId"] = "virtual_gen", d["participantCode"].astype(str), ""
        log.append(f"가상(모의 연구 가상 50): {len(d)}명 ({paths.VIRTUAL_PROFILES.name})")
        return d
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
    # 실제 + 가상을 함께 학습 (실제가 늘어도 가상을 자동으로 빼지 않음, 원칙 1)
    vg = virtual_gen(log)
    if paths.VIRTUAL_PROFILES.exists():
        vs = pd.DataFrame()
        log.append("가상(시트): 모의 연구 가상 50을 쓰므로 건너뜀")
    else:
        vs = virtual_sheet(log, real_ids)
    parts += [x for x in (vg, vs) if len(x)]
    real_only = n_real > 0 and not (len(vg) or len(vs))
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
