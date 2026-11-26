"""구글 시트 기록 한 줄 → 모델 지표 (원시 기록이 없을 때 쓰는 변환기).

시트 칸 이름은 apps-script.gs 의 COLUMNS 영문 키 기준입니다 (엑셀로 내려받은 한글 제목도 영문 키로 바꿔 줌).
앱이 화면에서 계산해 시트에 적은 요약값으로 analysis/extract_features.py 와 같은 뜻의 지표를 만듭니다.

| 지표 | 시트 칸으로 계산 |
|---|---|
| B01 신호등 반응시간 | sig_goRtMean |
| B02 반응 변동계수 | sig_goRtSd ÷ sig_goRtMean |
| B20 초록불 놓침률 | sig_omission ÷ (sig_goN + sig_omission) |
| D01 반응 저하 | sig_rtDrift (없으면 sig2_goRtMean ÷ sig_goRtMean) |
| B23 카드 위치 오류 | (cd_n − cd_hits) ÷ cd_n |
| N01 1-back 오답률 | nb_errRate (없으면 1 − nb_correct ÷ nb_n) |
| N04 1-back 반응시간 | nb_rtMean |
| M02 기억 유지 실패 | (rv_learned − rv_retained) ÷ rv_learned |
| M03 '모른다' 비율 | rv_dontKnow ÷ rv_n |
| M05 출처 기억 실패 | 1 − rv_sourceOk |

못 만드는 지표(B05 머뭇거림, B16 기울기, C01 흔들릴 때 정확도)는 빈칸 → 모델이 학습 데이터의 중간값으로 채웁니다.
차이: 시트의 반응시간 평균에는 150ms 안의 미리 누름이 빠지지 않았습니다 (원시 기록 쪽은 뺌).
"""
import math
import re

import numpy as np
import pandas as pd

from .config import ADJUST, RULE_ABILITIES
from .paths import ROOT

UNMAKEABLE = ["B05_머뭇거림_분당", "B16_기울기변동성_도", "C01_불안정시_정확도저하비"]


def header_map() -> dict:
    """apps-script.gs 의 COLUMNS 에서 '시트 제목 → 영문 키' (읽기만 함)"""
    txt = (ROOT / "apps-script.gs").read_text(encoding="utf-8")
    return {h: k for h, k in re.findall(r"\['([^']+)',\s*'([A-Za-z0-9_]+)'\]", txt)}


def to_keys(df: pd.DataFrame) -> pd.DataFrame:
    """한글 제목 칸을 영문 키로. 이미 영문 키면 그대로"""
    m = header_map()
    df = df.rename(columns={c: m.get(str(c).strip(), c) for c in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    return df.drop(columns=[c for c in ("phone",) if c in df.columns])   # 전화번호는 쓰지 않음


def num(v):
    """시트 값 → 숫자 (빈칸·글자는 NaN)"""
    if v is None:
        return np.nan
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v) if not (isinstance(v, float) and math.isnan(v)) else np.nan
    s = str(v).strip().replace(",", "")
    if s.upper() in ("TRUE", "참"):
        return 1.0
    if s.upper() in ("FALSE", "거짓"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def _div(a, b):
    return a / b if (not np.isnan(a) and not np.isnan(b) and b > 0) else np.nan


def features_from_sheet(r: dict) -> dict:
    g = lambda k: num(r.get(k))
    f = {c: g(c) for c, _, _ in ADJUST}
    go, sd, go_n, om = g("sig_goRtMean"), g("sig_goRtSd"), g("sig_goN"), g("sig_omission")
    f["B01_신호등_반응시간_ms"] = go if go > 0 else np.nan
    f["B02_신호등_반응시간_변동계수"] = _div(sd, go) if (not np.isnan(go_n) and go_n >= 2) else np.nan
    f["B20_신호등_놓침률"] = _div(om, (go_n if not np.isnan(go_n) else 0) + om) if not np.isnan(om) else np.nan
    drift = g("sig_rtDrift")
    f["D01_반응저하비_2회차대1회차"] = drift if drift > 0 else _div(g("sig2_goRtMean"), go)
    cd_n = g("cd_n")
    f["B23_표지판기억_오류"] = _div(cd_n - g("cd_hits"), cd_n)
    err = g("nb_errRate")
    f["N01_1back_오답률"] = err if not np.isnan(err) else (1 - _div(g("nb_correct"), g("nb_n")))
    f["N04_1back_반응시간_ms"] = g("nb_rtMean") if g("nb_rtMean") > 0 else np.nan
    learned = g("rv_learned")
    f["M02_기억유지_실패율"] = _div(learned - g("rv_retained"), learned)
    f["M03_모른다_비율"] = _div(g("rv_dontKnow"), g("rv_n"))
    ok = g("rv_sourceOk")
    f["M05_출처기억_실패"] = (1.0 - ok) if not np.isnan(ok) else np.nan
    for c in UNMAKEABLE:
        f[c] = np.nan
    for c, _ in RULE_ABILITIES:
        f[c] = g(c)
    return f


def summary_from_sheet(r: dict) -> dict:
    """화면 표시용 요약 (규칙 점수·코그메이트·참여번호)"""
    keep = ["participantCode", "institution", "isoTime", "timestamp", "cg_attention", "cg_memory", "cg_brainAge", "pf_age"]
    keep += [c for c, _ in RULE_ABILITIES]
    return {k: r.get(k) for k in keep if r.get(k) not in (None, "")}


def read_xlsx(path) -> pd.DataFrame:
    """사용자가 넣은 시트 내보내기(엑셀). '시트1' 탭, 없으면 첫 탭"""
    try:
        df = pd.read_excel(path, sheet_name="시트1", dtype=object)
    except ValueError:
        df = pd.read_excel(path, sheet_name=0, dtype=object)
    return to_keys(df)
