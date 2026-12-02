#!/usr/bin/env python3
"""AI 모델 업데이트 (새 버전 학습)

    python3 update_model.py                  # 실제 데이터가 늘었을 때만 새 버전 (하루 한 번 자동 실행이 이것)
    python3 update_model.py --force          # 실제가 그대로여도 새 버전 (예: 시트 엑셀을 새로 넣었을 때)

학습 데이터 = 실제(동기화) + 가상(생성 + data/commind-research.xlsx). 실제가 늘어도 가상은 자동으로 빼지 않음 (원칙 1).
결과는 models/history.json 과 models/versions/ 에 쌓이고, 서버는 새 모델을 알아서 다시 읽습니다.
"""
import argparse

from commind_ai import versions

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
ap.add_argument("--note", default="")
ap.add_argument("--trigger", default="수동")
a = ap.parse_args()

r = versions.train_version(force=a.force, note=a.note, trigger=a.trigger)
for line in r.get("log", []):
    print("  " + line)
print(r["message"])
e = r.get("entry")
if e:
    print(f"성능: {e['perf_status']}")
    for k, p in (e["perf"] or {}).items():
        g = (f", 등급 일치 {p['grade_agree']:.0%}" if "grade_agree" in p else "") + (
            f", C 기준 민감도 {p['sens_c']:.0%} · 특이도 {p['spec_c']:.0%}" if p.get("sens_c") is not None and p.get("spec_c") is not None else "")
        print(f"  {k}: r {p['r']:.2f}, 평균 오차 {p['mae']:.1f}{g} (실제 {p['n']}명)")
