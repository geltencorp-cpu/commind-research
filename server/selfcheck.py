#!/usr/bin/env python3
"""설치 점검: 서버를 띄우지 않고 모델·업데이트 기록·동기화·지표 추출·언어모델 리포트를 한 번씩 돌려 봅니다.
출력 전체를 복사해서 전달하면 문제를 찾기 쉽습니다.
(개인정보 없음: 리포트 시험은 가상 참여자로, 비밀 열쇠는 '있음/없음'만 표시)"""
import platform
import subprocess
import sys
import time

import joblib

from commind_ai import envfile, paths, records, versions

print("[점검 결과 시작]")
print(f"OS: {platform.platform()} | 파이썬 {sys.version.split()[0]}")
try:
    import xgboost, sklearn, fastapi, openpyxl
    print(f"패키지: xgboost {xgboost.__version__}, scikit-learn {sklearn.__version__}, fastapi {fastapi.__version__}, openpyxl {openpyxl.__version__}")
except Exception as e:
    print("패키지 문제:", e)

b = joblib.load(paths.CURRENT_MODEL)
m, table = b["model"], b["table"]
c = m.card
n_real = c.get("n_real", c["n"] if c["source"] == "real" else 0)
print(f"지금 모델: v{c.get('version', '?')} · 가상 {c.get('n_virtual', c['n'] - n_real)}명 + 실제 {n_real}명, 학습 {c['trained_at']}")
print(f"  성능: {c.get('perf_status', '측정 전')}")
for k, t in c["targets"].items():
    l = t.get("perf")
    if l:
        g = (f", 등급 일치 {l['grade_agree']:.0%}" if "grade_agree" in l else "") + (
            f", C 기준 민감도 {l['sens_c']:.0%} · 특이도 {l['spec_c']:.0%}" if l.get("sens_c") is not None and l.get("spec_c") is not None else "")
        print(f"  {t['name']}: {t['chosen_name']} | r {l['r']:.2f}, 평균 오차 {l['mae']:.1f}{g} (실제 {l['n']}명)")
    else:
        print(f"  {t['name']}: {t['chosen_name']} | 측정 전")

hist = versions.load_history()
print(f"업데이트 기록: {len(hist)}개 버전" + (" | " + ", ".join(
    f"v{e['version']}({e['date']}, 가상 {e['n_virtual']}+실제 {e['n_real']}, {'성능 있음' if e['perf'] else '측정 전'})" for e in hist[-5:]) if hist else ""))
missing = [e["file"] for e in hist if not (paths.VERSIONS / e["file"]).exists()]
print("버전별 모델 파일: " + ("모두 있음" if not missing else f"없는 파일 {missing}"))
print(f"시트 엑셀(가상): {'있음' if paths.SHEET_XLSX.exists() else '없음'} ({paths.SHEET_XLSX.name})")

# 동기화 (열쇠 값은 출력하지 않음)
print(f"동기화 열쇠(SYNC_KEY): {'있음' if envfile.get('SYNC_KEY') else '열쇠 없음'} | 접속 비밀번호(COMMIND_PASSWORD): {'있음' if envfile.get('COMMIND_PASSWORD') else '없음 → 실제 기록은 화면에 안 보임'}")
st = records.read_json(paths.SYNC_STATUS, None)
print("마지막 동기화: " + (f"{st['at']} {'성공' if st['ok'] else '멈춤'} · {st['message']}" if st else "아직 없음"))
rows = records.row_list()
print(f"받은 현장 기록: 시트 {len(rows)}건 (시험 {sum(records.is_test(r) for r in rows)}), 원시 기록 {len(list(paths.RAW.glob('*.json'))) if paths.RAW.exists() else 0}건")
try:
    out = subprocess.run(["systemctl", "--user", "list-timers", "--all", "--no-pager"], capture_output=True, text=True, timeout=10).stdout
    for name in ("commind-sync.timer", "commind-retrain.timer"):
        line = next((l for l in out.splitlines() if name in l), None)
        print(f"자동 실행 {name}: " + ("등록됨 · 다음 " + " ".join(line.split()[:3]) if line else "등록 안 됨"))
except Exception as e:
    print("자동 실행 확인 못 함:", type(e).__name__)

# 지표 추출 (분석 코드 불러오기)
try:
    from commind_ai.features import extract  # noqa: F401
    print("지표 추출 코드: OK")
except Exception as e:
    print("지표 추출 코드 문제:", e)

# 리포트 (언어모델) — 가상 참여자로 시험
from commind_ai import report
st = report.ollama_ok()
print(f"올라마: {'켜짐' if st['running'] else '꺼짐'} | 모델 {st['model']} {'설치됨' if st.get('installed') else '없음'}"
      + (f" | 설치된 모델 {st.get('models')}" if st["running"] else ""))
virt = table[table["source"] != "real"] if "source" in table else table
i = min(11, len(virt) - 1)
row = virt.iloc[i].to_dict()
pid = str(row.get("uid", row.get("participantCode")))
pred = m.predict(row)
f = report.facts(pred, None, "어르신")
t0 = time.time()
r = report.write(f)
print(f"리포트 시험 (가상 {pid}): 작성 {r['source']} ({time.time() - t0:.1f}초)"
      + (f" | 안전장치: {r['guard']}" if r["guard"] else " | 안전장치 통과"))
print("--- 리포트 ---")
print(r["text"])
if r.get("rejected"):
    print("--- 안전장치가 걸러 낸 언어모델 답 ---")
    print(r["rejected"])
print("[점검 결과 끝]")
