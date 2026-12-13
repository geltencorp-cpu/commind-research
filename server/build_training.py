#!/usr/bin/env python3
"""현장 데이터 → 학습용 표 (training.csv)

1) 드라이브 COMMIND_원시기록 폴더를 내려받아 지표 표를 만듭니다.
       python3 ../analysis/extract_features.py ~/내려받은/COMMIND_원시기록 -o data/features.csv
2) 구글 시트 첫 번째 탭을 CSV로 내려받습니다 (파일 > 다운로드 > CSV) → data/sheet.csv
3) 두 표를 기록ID로 이어 붙여 학습용 표를 만듭니다.
       python3 build_training.py data/features.csv data/sheet.csv -o data/training.csv
4) 학습
       python3 train.py --data data/training.csv --source real

빼는 기준 (CLAUDE.md 원칙 1, 3):
- 자동 입력 프로그램 기록 (--raw-dir 의 원시 기록 device.ua 에 config.AUTO_INPUT_UA, 예: SM-T870)
- 실제로 인정하지 않는 줄: 드라이브 원시 기록(JSON)이 없는 줄(= 1)의 지표 표에 없는 기록ID),
  기록ID 앞부분(36진수 시각 = 검사 시작)이 시트 'ISO시각'(저장 시각)보다 0~60분 앞서지 않는 줄.
  시트에 손으로 넣은 줄이 학습에 들어가지 않게 합니다. 뺀 줄 수와 이유를 화면에 보여 줍니다.
- 참여번호가 없거나 T로 시작(진행자 시험), 코그메이트 점수가 없거나 집중력 0.0(검사 미완료),
지정 기록ID(config.EXCLUDE_RECORD_IDS). 같은 사람이 여러 번 했으면 첫 검사만 씁니다(연습 효과를 피하려고).
자동 동기화를 쓰면 이 단계 없이 update_model.py 가 알아서 합니다. 손으로 내려받았을 때만 씁니다.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from commind_ai.config import ADJUST, BRAIN_AGE_COL, RULE_ABILITIES, TARGETS, feature_list
from commind_ai.dataset import auto_input_ids, clean_real, verify_real

ROOT = Path(__file__).resolve().parents[1]


def sheet_headers():
    """apps-script.gs 의 COLUMNS 에서 '시트 제목 → 영문 키' 표를 읽음"""
    txt = (ROOT / "apps-script.gs").read_text(encoding="utf-8")
    return {h: k for h, k in re.findall(r"\['([^']+)',\s*'([A-Za-z0-9_]+)'\]", txt)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("sheet")
    ap.add_argument("-o", "--out", default="data/training.csv")
    ap.add_argument("--raw-dir", help="원시 기록 JSON 폴더 (자동 입력 기록 검사용, 1)에서 쓴 폴더)")
    a = ap.parse_args()

    f = pd.read_csv(a.features, dtype={"연구참여번호": str, "기록ID": str})
    s = pd.read_csv(a.sheet, dtype=str).rename(columns=sheet_headers())
    keep = ["recordId", "participantCode", "isoTime", "cg_attention", "cg_memory", "cg_brainAge", "cg_order"] + [c for c, _ in RULE_ABILITIES]
    s = s[[c for c in keep if c in s]]
    if "recordId" not in s or "isoTime" not in s:
        raise SystemExit("시트 CSV에 '기록ID' 또는 'ISO시각' 칸이 없습니다. 첫 번째 탭 전체를 CSV로 내려받았는지 확인해 주세요.")
    log = [f"지표(원시 기록) {len(f)}줄, 시트 {len(s)}줄"]
    auto = auto_input_ids(Path(a.raw_dir).expanduser()) if a.raw_dir else set()
    if not a.raw_dir:
        log.append("자동 입력 기록 검사: --raw-dir 가 없어 건너뜀 (원시 기록 폴더를 주면 device.ua 로 검사)")
    s = verify_real(s, log, raw_ids=set(f["기록ID"].dropna().astype(str)), auto_ids=auto)   # 실제로 인정하는 줄만
    d = f.merge(s, left_on="기록ID", right_on="recordId", how="inner")
    log.append(f"기록ID로 이어진 줄 {len(d)}")

    d["participantCode"] = d["participantCode"].fillna(d.get("연구참여번호"))
    d = clean_real(d, log)   # T·코그메이트 미완료·지정 기록ID·재검사 제외 (동기화 학습과 같은 기준)

    cols = ["participantCode", "기록ID"] + [c for c, _, _ in ADJUST]
    for t in TARGETS.values():
        cols += [c for c, _, _ in feature_list(t["groups"])]
    cols += [c for c, _ in RULE_ABILITIES] + ["cg_attention", "cg_memory", BRAIN_AGE_COL, "cg_order"]
    out = d[[c for c in dict.fromkeys(cols) if c in d]]
    out.to_csv(a.out, index=False, encoding="utf-8-sig")
    print("\n".join(log))
    print(f"학습용 {len(out)}명 → {a.out}")
    miss = out.isna().mean()
    miss = miss[miss > 0.2]
    if len(miss):
        print("빈칸이 20% 넘는 지표 (모델은 평균으로 채움): " + ", ".join(f"{k} {v:.0%}" for k, v in miss.items()))


if __name__ == "__main__":
    main()
