#!/usr/bin/env python3
"""CSV 표 하나로 직접 학습 → 새 버전으로 보관 (models/versions/, models/history.json)

    python3 train.py --data data/virtual_training.csv --source virtual     # 가상 표만
    python3 train.py --data data/training.csv --source real                # 현장 표만 (build_training.py 결과)

보통은 update_model.py 를 씁니다 (실제 + 가상을 알아서 모으고 실제가 늘었을 때만 새 버전).
성능(r, 평균 오차, 등급 일치)은 실제 데이터로만 재며, 실제가 10명보다 적으면 '측정 전'입니다.
"""
import argparse

import numpy as np
import pandas as pd

from commind_ai.config import REAL_WEIGHT
from commind_ai.model import CommindModel
from commind_ai.versions import save_version

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--source", choices=["virtual", "real"], required=True)
ap.add_argument("--note", default="")
a = ap.parse_args()

df = pd.read_csv(a.data, dtype={"participantCode": str})
df["source"] = "real" if a.source == "real" else "virtual_gen"
df["uid"] = df["participantCode"].astype(str)
df["weight"] = np.where(df["source"] == "real", REAL_WEIGHT, 1.0)
m = CommindModel().fit(df, note=a.note)
e = save_version(m, df, trigger="train.py", note=a.note)

c = m.card
print(f"학습 완료: 새 버전 v{e['version']} (가상 {c['n_virtual']}명 + 실제 {c['n_real']}명)")
print(f"성능: {c['perf_status']}")
for k, t in c["targets"].items():
    l = t.get("perf")
    if l:
        extra = (f"  등급 일치 {l['grade_agree']:.0%}" if "grade_agree" in l else "") + (
            f"  C 기준 민감도 {l['sens_c']:.0%} · 특이도 {l['spec_c']:.0%}" if l.get("sens_c") is not None and l.get("spec_c") is not None else "")
        print(f"- {t['name']}: {t['chosen_name']} | r {l['r']:.2f}  평균 오차 {l['mae']:.1f}{extra}")
    else:
        print(f"- {t['name']}: {t['chosen_name']} | 측정 전")
    mk = t.get("mock")
    if mk:
        print(f"    [{mk['label']}] 가상 {c['n_virtual']}명 LOOCV (실제 성능 아님)")
        rows = mk["compare"].items() if "compare" in mk else [(t["chosen_name"], mk["perf"])]
        for name, l in rows:
            nm = {"linear": "규제 선형회귀", "xgboost": "XGBoost"}.get(name, name)
            mark = " ← 고른 모델" if name == t["chosen"] else ""
            extra = (f"  등급 일치 {l['grade_agree']:.0%}  κ {l['kappa']:.2f}" if "grade_agree" in l else "")
            if l.get("sens_c") is not None and l.get("spec_c") is not None:
                extra += f"  C 기준 민감도 {l['sens_c']:.0%} · 특이도 {l['spec_c']:.0%}"
            elif "c_counts" in l:
                extra += "  C 기준 민감도·특이도 계산 불가 (C 또는 비C 0명)"
            print(f"      {nm}: r {l['r']:.2f}  평균 오차 {l['mae']:.1f}{extra}{mark}")
        if "age_only_mae" in mk:
            print(f"      (비교) 나이만 쓴 뇌 나이 평균 오차 {mk['age_only_mae']:.1f}")
        if "compare" in mk:
            print("      LSTM: 아직 구현 전 (CLAUDE.md 원칙 5 '구현 예정')")
    if "importance" in t:
        print("    중요 지표: " + ", ".join(c for c, _ in t["importance"][:4]))
