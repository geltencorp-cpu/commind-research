#!/usr/bin/env python3
"""외부 검증: 저장된 모델(기본 v2)을 재학습 없이 그대로 불러와 학습에 쓰지 않은 실제 사용자를 예측하고 코그메이트와 비교

    python3 validate_external.py              # v2 로 검증 (보고서 흐름 ③, CLAUDE.md 원칙 1)
    python3 validate_external.py --version 3  # 다른 버전으로
    python3 validate_external.py --dry-run    # 결과만 보고 '검증 마침' 표시는 남기지 않음

대상: 동기화된 실제 기록 중
  - 실제 인정 검사 통과 (드라이브 원시 기록 있음, 기록ID 시각이 검사 시각과 0~60분 안)
  - 참여번호가 P 로 시작, 코그메이트 점수 있음(집중력 0 아님), 같은 사람은 첫 검사만
  - 가상 50 을 만들 때 쓴 시험 기록의 사람(config.PILOT_CODES)·지정 기록ID 제외
  - 그 모델의 학습에 들어간 사람 제외 (학습에 쓰지 않은 사람만 = 외부 검증)
  - 이미 외부 검증을 마친 기록 제외 (새로 들어온 사람만, --include-validated 로 모두)
결과: 화면 + server/data/validation/ 아래 CSV·JSON (실제 데이터: 커밋 금지).
검증한 기록ID 는 validated.json 에 남고, 재학습(update_model.py)은 이 기록만 넣습니다 (③ 다음 ④).
"""
import argparse
import datetime as dt
import json
import sys

import joblib
import numpy as np
import pandas as pd

from commind_ai import dataset, paths
from commind_ai.config import BRAIN_AGE_COL, EXCLUDE_RECORD_IDS, PILOT_CODES, TARGETS, grade
from commind_ai.model import _metrics

LABEL = "외부 검증 – 실제 데이터 (학습에 쓰지 않은 사람, 재학습 없음)"


def load_version(v: int):
    f = paths.VERSIONS / f"commind_v{v:03d}.joblib"
    if not f.exists():
        sys.exit(f"모델 v{v} 파일이 없습니다: {f}")
    b = joblib.load(f)
    m, table = (b["model"], b.get("table")) if isinstance(b, dict) else (b, None)
    return m, table, f


def metrics(y, p, graded):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p = y[ok], p[ok]
    if len(y) < 3 or np.std(y) == 0 or np.std(p) == 0:
        return {"n": int(len(y)), "mae": float(np.mean(np.abs(p - y))) if len(y) else None,
                "note": "3명 미만이거나 값이 모두 같아 r 계산 불가"}
    return _metrics(y, p, graded=graded)


def fmt(l, graded):
    if l.get("r") is None:
        mae = f"평균 오차 {l['mae']:.1f}" if l.get("mae") is not None else "평균 오차 -"
        return f"{mae} ({l['note']}, {l['n']}명)"
    s = f"r {l['r']:.2f}, 평균 오차 {l['mae']:.1f}"
    if graded:
        s += f", 등급 일치 {l['grade_agree']:.0%}"
        if l.get("sens_c") is not None and l.get("spec_c") is not None:
            s += f", C 기준 민감도 {l['sens_c']:.0%} · 특이도 {l['spec_c']:.0%}"
    return s + f" ({l['n']}명)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=2)
    ap.add_argument("--prefix", default="P", help="검증할 참여번호 앞글자 (기본 P)")
    ap.add_argument("--dry-run", action="store_true", help="검증 마침 표시(validated.json)를 남기지 않음")
    ap.add_argument("--include-validated", action="store_true", help="이미 외부 검증을 마친 기록도 다시 예측 (기본은 새 기록만)")
    a = ap.parse_args()

    m, table, f = load_version(a.version)
    c = m.card
    print(f"[{LABEL}]")
    print(f"모델 v{a.version} ({f.name}, 재학습 없음): 가상 {c['n_virtual']}명 + 실제 {c['n_real']}명으로 학습, 메모 '{c.get('note', '')}'")

    log = []
    d = dataset.real_records(log)   # 실제 인정 검사 + T·코그메이트 미완료·재검사 제외
    for line in log:
        print("  " + line)
    if not len(d):
        print("검증할 실제 기록이 없습니다.")
        return
    n0 = len(d)
    code = d["participantCode"].astype(str).str.strip().str.upper()
    d = d[code.str.startswith(a.prefix.upper())]
    print(f"  참여번호가 {a.prefix}로 시작하지 않음 제외 {n0 - len(d)}")
    n0 = len(d)
    d = d[~d["participantCode"].astype(str).str.upper().isin({x.upper() for x in PILOT_CODES})
          & ~d["recordId"].astype(str).isin(EXCLUDE_RECORD_IDS)]
    who = f"가상 50 만들 때 쓴 시험 기록의 사람({', '.join(sorted(PILOT_CODES))})·" if PILOT_CODES else ""
    print(f"  {who}지정 기록ID 제외 {n0 - len(d)}")
    if table is not None and len(table):
        trained_r = set(table.get("recordId", pd.Series(dtype=str)).dropna().astype(str)) - {""}
        trained_u = set(table.loc[table.get("source", "") == "real", "uid"].astype(str)) if "source" in table else set()
        n0 = len(d)
        d = d[~d["recordId"].astype(str).isin(trained_r) & ~d["participantCode"].astype(str).isin(trained_u)]
        print(f"  이 모델 학습에 이미 쓴 사람 제외 {n0 - len(d)}")
    if not a.include_validated:
        done0 = dataset.validated_ids()
        n0 = len(d)
        d = d[~d["recordId"].astype(str).isin(done0)]
        print(f"  이미 외부 검증을 마친 기록 제외 {n0 - len(d)} (다시 보려면 --include-validated)")
    if not len(d):
        print("검증할 실제 기록이 없습니다.")
        return

    rows = []
    for _, r in d.iterrows():
        feats = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
        p = m.predict(feats)
        row = {"participantCode": r["participantCode"], "recordId": r["recordId"]}
        for key, t in TARGETS.items():
            col = t["col"]
            yv = float(r[col])
            row[f"pred_{key}"] = p[key]["score"]
            row[col] = yv
            row[f"pred_grade_{key}"] = grade(p[key]["score"])
            row[f"cg_grade_{key}"] = grade(yv)
        yb = pd.to_numeric(pd.Series([r.get(BRAIN_AGE_COL)]), errors="coerce")[0]
        row["pred_brainAge"] = p.get("brain_age", {}).get("score", np.nan)
        row[BRAIN_AGE_COL] = yb
        rows.append(row)
    out = pd.DataFrame(rows)

    summary = {}
    for key, t in TARGETS.items():
        summary[key] = metrics(out[t["col"]], out[f"pred_{key}"], graded=True)
    summary["brain_age"] = metrics(out[BRAIN_AGE_COL], out["pred_brainAge"], graded=False)

    # 화면: 사람별
    names = {k: t["name"] for k, t in TARGETS.items()}
    print(f"\n사람별 ({len(out)}명) — 예측 / 코그메이트 (예측 등급 / 실제 등급)")
    for _, r in out.iterrows():
        parts = [f"{names[k]} {r[f'pred_{k}']:.1f} / {r[t['col']]:.1f} ({r[f'pred_grade_{k}']}/{r[f'cg_grade_{k}']})"
                 for k, t in TARGETS.items()]
        b = (f"뇌 나이 {r['pred_brainAge']:.1f} / {r[BRAIN_AGE_COL]:.1f}"
             if not (pd.isna(r["pred_brainAge"]) or pd.isna(r[BRAIN_AGE_COL])) else "뇌 나이 -")
        print(f"  {r['participantCode']}: " + " | ".join(parts + [b]))
    print(f"\n요약 [{LABEL}]")
    for key in TARGETS:
        print(f"  {names[key]}: {fmt(summary[key], True)}")
    print(f"  뇌 나이: {fmt(summary['brain_age'], False)}")

    # 저장 (server/data/validation/ — .gitignore)
    paths.VALIDATION.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv = paths.VALIDATION / f"external_v{a.version:03d}_{stamp}.csv"
    out.to_csv(csv, index=False, encoding="utf-8-sig")
    (paths.VALIDATION / f"external_v{a.version:03d}_{stamp}.json").write_text(json.dumps(
        {"label": LABEL, "model_version": a.version, "at": stamp, "n": len(out),
         "model_trained_on": {"n_virtual": c["n_virtual"], "n_real": c["n_real"]}, "summary": summary},
        ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"\n저장: {csv}")
    if a.dry_run:
        print("--dry-run: 검증 마침 표시는 남기지 않았습니다 (재학습에 아직 안 들어감).")
        return
    done = dataset.validated_ids()
    new = 0
    for _, r in out.iterrows():
        rid = str(r["recordId"])
        if rid not in done:
            new += 1
            done[rid] = {"participantCode": str(r["participantCode"]), "model_version": a.version, "at": stamp}
    tmp = paths.VALIDATED.with_suffix(".tmp")
    tmp.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(paths.VALIDATED)
    print(f"검증 마침 표시: 새로 {new}건 (모두 {len(done)}건) → 이제 재학습(update_model.py)에 들어갈 수 있습니다.")


if __name__ == "__main__":
    main()
