#!/usr/bin/env python3
"""인지 프로필별 가상 데이터 (모의 연구 – 가상 데이터, 실제 사람 아님).

만드는 방법 (보고서 3.2.6 '가상 데이터 생성 근거'와 같음)
  1) 기준값: 앱으로 실제 수집한 시험 기록(진행자·연구진, 42~70세)의 지표에서
     지표마다 가운데 값(중앙값)과 퍼짐(MAD×1.4826)을 구한다. → 값의 범위와 단위가 실제 앱 기록을 따른다.
  2) 인지 프로필: 숨은 능력 3개(주의 a, 집중 f, 기억 m, 표준편차 단위)를 프로필마다 옮긴다.
       정상 노화형  a  0.0  f  0.0  m  0.0
       주의 저하형  a -1.0  f -1.0  m -0.3   (가정값)
       기억 저하형  a -0.5  f -0.5  m -2.2   (CBB: 기억성 MCI에서 학습·작업기억 g=2.2, 주의 g=0.5; Maruff et al., 2013)
       복합 저하형  a -1.0  f -1.0  m -3.3   (CBB: 알츠하이머병에서 g=3.3, 1.0; Maruff et al., 2013)
  3) 나이: 65~89세. 숨은 능력이 나이 1살마다 0.04 SD 낮아지고, 반응시간 지표는 기준 나이보다
     1살 많을 때마다 1% 느려진다 (둘 다 가정값).
  4) 지표 = 기준값 + 퍼짐 × (숨은 능력에서 온 부분 0.6 + 개인차 0.8). 비율 지표는 실제 문항 수로 뽑는다.
  5) 코그메이트 점수(정답): 정상 노화형 평균 24점, 표준편차 6점(가정값)에서 숨은 능력만큼 옮기고 0~50으로 자른다.

열 이름은 server/make_virtual_training.py 및 실제 학습표(build_training.py)와 같다.
'profile' 열은 확인용이며 모델 입력이 아니다.

    python3 analysis/make_virtual_profiles.py --pilot pilot_features.csv -o virtual_profiles.csv
      (pilot_features.csv = extract_features.py 로 시험 기록 원시 JSON에서 만든 표. 저장소에 올리지 않는다)
"""
import argparse

import numpy as np
import pandas as pd

PROFILES = {  # 이름: (사람 수, 주의 a, 집중 f, 기억 m)
    "정상 노화형": (20, 0.0, 0.0, 0.0),
    "주의 저하형": (10, -1.0, -1.0, -0.3),
    "기억 저하형": (12, -0.5, -0.5, -2.2),
    "복합 저하형": (8, -1.0, -1.0, -3.3),
}
AGE_SLOPE_Z = -0.04      # 나이 1살당 숨은 능력 변화 (가정값)
RT_PER_YEAR = 0.01       # 나이 1살당 반응시간 증가 비율 (가정값)
CG_MEAN, CG_SD = 24.0, 6.0  # 정상 노화형 코그메이트 점수 (가정값)

# 연속 지표: (열, 숨은 능력, 반응시간인지, 아래 한계)  — 값이 클수록 나쁨
CONT = [
    ("B01_신호등_반응시간_ms", "a", True, 250),
    ("B02_신호등_반응시간_변동계수", "f", False, 0.05),
    ("D01_반응저하비_2회차대1회차", "f", False, 0.4),
    ("B05_머뭇거림_분당", "f", False, 0),
    ("B16_기울기변동성_도", "f", False, 0.3),
    ("C01_불안정시_정확도저하비", "f", False, 0.5),
    ("N04_1back_반응시간_ms", "m", True, 400),
]
# 비율 지표: (열, 숨은 능력, 문항 수, 기준 확률 아래 한계)
RATE = [
    ("B20_신호등_놓침률", "a", 6, 0.03),
    ("B23_표지판기억_오류", "m", 4, 0.10),
    ("N01_1back_오답률", "m", 12, 0.04),
    ("M02_기억유지_실패율", "m", 3, 0.08),
    ("M03_모른다_비율", "m", 4, 0.05),
]


def pilot_reference(pilot):
    ref = {"age": float(pilot["pf_age"].median()), "n": int(len(pilot))}
    for col, *_ in CONT:
        x = pilot[col].dropna()
        med = float(x.median())
        mad = float((x - med).abs().median() * 1.4826)
        ref[col] = (med, max(mad, 0.15 * abs(med), 1e-3), int(len(x)))
    for col, _, _, floor in RATE:
        x = pilot[col].dropna()
        ref[col] = (max(float(x.mean()), floor), int(len(x)))
    x = pilot["M05_출처기억_실패"].dropna()
    ref["M05_출처기억_실패"] = (max(float(x.mean()), 0.10), int(len(x)))
    return ref


def make(ref, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for name, (n, sa, sf, sm) in PROFILES.items():
        for _ in range(n):
            rows.append(name)
    rng.shuffle(rows)
    N = len(rows)
    prof = np.array(rows)
    shift = {k: np.array([PROFILES[p][i] for p in prof]) for i, k in ((1, "a"), (2, "f"), (3, "m"))}

    age = rng.integers(65, 90, N)
    edu = rng.choice([0, 6, 9, 12, 16], N, p=[0.12, 0.33, 0.2, 0.25, 0.1])
    digital = rng.choice([0, 1, 2, 3], N, p=[0.3, 0.3, 0.2, 0.2])
    tremor = (rng.random(N) < 0.2).astype(int)
    common = rng.normal(0, 1, N)
    age_z = AGE_SLOPE_Z * (age - 77)
    z = {}
    for k in "afm":
        z[k] = shift[k] + age_z + 0.5 * common + np.sqrt(0.75) * rng.normal(0, 1, N)
    sig = lambda v: 1 / (1 + np.exp(-v))
    logit = lambda p: np.log(p / (1 - p))

    d = pd.DataFrame({
        "participantCode": [f"V{i + 1:03d}" for i in range(N)],
        "profile": prof,
        "pf_age": age, "pf_eduYears": edu, "pf_digital": digital, "pf_tremor": tremor,
    })
    for col, k, is_rt, lo in CONT:
        med, sd, _ = ref[col]
        center = med * (1 + RT_PER_YEAR * (age - ref["age"])) if is_rt else med
        extra = 0.0
        if is_rt:
            extra = -0.15 * sd * digital + 0.3 * sd * tremor
        if col.startswith(("B16", "C01")):
            extra = 0.4 * sd * tremor
        v = center + sd * (-0.6 * z[k] + 0.8 * rng.normal(0, 1, N)) + extra
        d[col] = np.clip(v, lo, None).round(0 if is_rt else 3)
    for col, k, items, _ in RATE:
        p0, _ = ref[col]
        p = sig(logit(p0) - 0.9 * z[k])
        d[col] = (rng.binomial(items, p) / items).round(3)
    p0, _ = ref["M05_출처기억_실패"]
    d["M05_출처기억_실패"] = (rng.random(N) < sig(logit(p0) - 0.9 * z["m"])).astype(int)

    # 앱 규칙 점수 (지남력·시공간·집행기능·언어, 100점 환산) — 검증 전 지표, 모델 입력 아님
    clip = np.clip
    d["cog_orientation"] = clip(np.round((0.85 + 0.08 * z["m"] + rng.normal(0, 0.1, N)) * 25) * 4, 0, 100)
    d["cog_visuospatial"] = clip(np.round(7 + 1.5 * z["a"] + rng.normal(0, 1.5, N)) * 10, 0, 100)
    d["cog_executive"] = clip(np.round((0.8 + 0.08 * z["a"] + rng.normal(0, 0.08, N)) * 15) / 15 * 100, 0, 100).round(0)
    d["cog_language"] = clip(np.round((0.85 + 0.06 * z["m"] + rng.normal(0, 0.1, N)) * 4) * 25, 0, 100)

    # 코그메이트 (정답): 주의·집중력은 a와 f, 기억력은 m을 따른다
    att = CG_MEAN + CG_SD * (0.55 * z["a"] + 0.35 * z["f"]) + rng.normal(0, 2.5, N)
    mem = CG_MEAN + CG_SD * 0.9 * z["m"] + rng.normal(0, 2.5, N)
    d["cg_attention"] = clip(att, 0, 50).round(1)
    d["cg_memory"] = clip(mem, 0, 50).round(1)
    d["cg_brainAge"] = (age + 0.6 * (CG_MEAN - (d["cg_attention"] + d["cg_memory"]) / 2) + rng.normal(0, 2, N)).round(1)

    # 센서가 없는 기기 약 8%
    nos = rng.random(N) < 0.08
    d.loc[nos, ["B16_기울기변동성_도", "C01_불안정시_정확도저하비"]] = np.nan
    return d


def basis_text(ref):
    lines = [f"기준 시험 기록 {ref['n']}건, 기준 나이(중앙값) {ref['age']:.0f}세"]
    for col, *_ in CONT:
        med, sd, n = ref[col]
        lines.append(f"  {col}: 중앙값 {med:.3g}, 퍼짐 {sd:.3g} (n={n})")
    for col, *_ in RATE:
        p, n = ref[col]
        lines.append(f"  {col}: 기준 확률 {p:.3f} (n={n})")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True, help="extract_features.py 로 만든 시험 기록 지표 CSV")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("-o", "--out", default="virtual_profiles.csv")
    a = ap.parse_args()
    pilot = pd.read_csv(a.pilot)
    ref = pilot_reference(pilot)
    df = make(ref, a.seed)
    df.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(basis_text(ref))
    print(f"가상 {len(df)}명 → {a.out}  (모의 연구 – 가상 데이터)")
