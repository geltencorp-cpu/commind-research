#!/usr/bin/env python3
"""여러 모델 한꺼번에 비교 (라쏘 포함, AutoML 방식) → server/data/model_compare.json

    python3 compare_models.py                 # 두 조건 모두 (지금 모델과 같은 조건 / 실제만·지표 전체)
    python3 compare_models.py --only same     # 한 조건만
    python3 compare_models.py --models ridge,lasso,xgboost

결과는 대시보드 '여러 모델 비교' 화면(/models)에서 봅니다.
성능은 실제 데이터 LOOCV 로만 재고, 결과 파일에는 모델별 숫자만 남깁니다 (사람별 값 없음).
지금 모델 학습에는 영향을 주지 않습니다 (새 버전을 만들지 않음).
"""
import argparse
import sys
import warnings

from commind_ai import compare

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--only", choices=["same", "allfeat"])
ap.add_argument("--models", help="쉼표로 구분: " + ",".join(compare.MODELS))
a = ap.parse_args()
models = a.models.split(",") if a.models else None
if models and set(models) - set(compare.MODELS):
    sys.exit("모르는 모델: " + ",".join(set(models) - set(compare.MODELS)))
print("여러 모델 비교 시작 (실제 참여자 한 명씩 빼고 확인 · 몇 분 걸립니다)")
out = compare.run(models=models, settings=(a.only,) if a.only else ("same", "allfeat"))
if out.get("status"):
    print(out["status"])
    sys.exit(0)
for line in out.get("log", []):
    print(line)
for sk, s in out["settings"].items():
    print(f"\n== {s['title']} ==  {s['desc']}")
    for tk, t in s["targets"].items():
        print(f"-- {t['name']} (지표 {t['n_features']}개)")
        rows = sorted(t["rows"], key=lambda r: r["mae"])
        for r in rows:
            rr = "  –  " if r["r"] is None else f"{r['r']:5.2f}"
            sens = "–" if r.get("sens_c") is None else f"{r['sens_c']:.0%}"
            print(f"   {r['name']:<28} r {rr}  평균 오차 {r['mae']:4.1f}  등급 일치 {r['grade_agree']:.0%}"
                  f"  κw {r['kappa']:.2f}  C 민감도 {sens}{'  ← 지금 모델 후보' if r['current'] else ''}")
        if t.get("lasso"):
            L = t["lasso"]
            nm = lambda c: c if c.startswith("pf_") else c.split("_")[0]
            print(f"   라쏘가 남긴 지표 {L['n_kept']}/{L['n_all']}: " + ", ".join(nm(c) for c, _ in L["kept"][:10]))
            st = L.get("stability")
            if st:
                f = sorted(st["freq"].items(), key=lambda x: -x[1])
                often = [f"{nm(c)} {v:.0%}" for c, v in f if v >= 0.8]
                print(f"   한 명씩 뺀 {st['n_folds']}회 중 80% 이상 뽑힌 지표 {len(often)}개: " + ", ".join(often[:15]))
print(f"\n저장: {compare.OUT}  ({out.get('sec')}초)")
