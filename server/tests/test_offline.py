#!/usr/bin/env python3
"""열쇠 없이 하는 시험 (가짜 Apps Script 응답 + 가짜 엑셀, 임시 폴더만 씀)

    cd server && .venv/bin/python tests/test_offline.py

진짜 server/data, server/models, server/.env 는 건드리지 않습니다. 모든 기록은 가짜(시험용)입니다.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

SERVER = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="commind_test_"))
os.environ.update(COMMIND_DATA_DIR=str(TMP / "data"), COMMIND_MODELS_DIR=str(TMP / "models"),
                  COMMIND_ENV_FILE=str(TMP / "fake.env"), COMMIND_MODEL=str(TMP / "models" / "commind.joblib"))
for k in ("SYNC_KEY", "SYNC_URL", "COMMIND_PASSWORD"):
    os.environ.pop(k, None)
os.environ["COMMIND_REQUIRE_VALIDATION"] = "0"   # 1~9 는 검증 게이트 없이, 10) 에서 켜고 시험
(TMP / "data").mkdir()
(TMP / "models").mkdir()
sys.path.insert(0, str(SERVER))

FAKE_KEY = "fake-test-key-0123456789abcdef"   # 시험용 가짜 열쇠 (진짜 아님)
ok_count = 0


def check(cond, msg):
    global ok_count
    if not cond:
        print("실패:", msg)
        sys.exit(1)
    ok_count += 1
    print("  통과:", msg)


# ---------------------------------------------------------- 가짜 원시 기록 / 시트 기록
rng = np.random.default_rng(7)
import datetime as _dt
T0 = _dt.datetime(2026, 11, 26, 1, 0, tzinfo=_dt.timezone.utc)


def b36(n):
    d = "0123456789abcdefghijklmnopqrstuvwxyz"
    out = ""
    while n:
        n, k = divmod(n, 36)
        out = d[k] + out
    return out or "0"


def iso(t):
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def fake_person(i, code, cg=True):
    z = rng.normal()
    start = T0 + _dt.timedelta(minutes=30 * i)
    rid = f"{b36(int(start.timestamp() * 1000))}-{code.lower()}x"   # 앱과 같은 형식: 검사 시작 시각(36진수)-임의
    rts = [max(300, 800 - 80 * z + rng.normal(0, 90)) for _ in range(6)]
    rts2 = [r * (1.05 - 0.03 * z) for r in rts]
    ev = [[0, "slide", "q14", None]]
    t = 1000
    for rnd, arr in ((1, rts), (2, rts2)):
        for k, rt in enumerate(arr):
            color = "red" if k in (2, 5) else "green"
            ev.append([t, "signal_on", "q14" if rnd == 1 else "q18", {"trial": k, "color": color, "round": rnd}])
            if color == "green" and not (z < -1 and k == 0):
                ev.append([t + rt, "signal_press", "q14", {"trial": k, "first": True, "lightOn": True, "rt": rt, "round": rnd}])
            t += 2500
    ev.append([t, "slide", "q16", None])
    picks = [bool(rng.random() < 0.6 + 0.15 * z) for _ in range(4)]
    for p in picks:
        t += 1500
        ev.append([t, "card_pick", "q16", {"correct": p, "rt": 1500 + rng.normal(0, 200), "dist": 0 if p else 1}])
    ev.append([t, "slide", "q17", None])
    nb = []
    for k in range(10):
        t += 1800
        c = bool(rng.random() < 0.8 + 0.08 * z)
        nb.append(c)
        ev.append([t, "nback_resp", "q17", {"target": k % 3 == 0, "correct": c, "resp": "same", "rt": 1300 - 150 * z}])
    rv = []
    for q in (9, 10, 11, 12):
        t += 3000
        c = bool(rng.random() < 0.7 + 0.1 * z)
        rv.append(c)
        ev.append([t, "review_answer", f"q{q}", {"q": q, "correct": c, "dk": False, "src": "q4", "srcCorrect": 1, "rtMs": 4000, "delayMs": 60000}])
    ev.append([t + 1000, "slide", "result", None])
    age = int(rng.integers(66, 88))
    att = round(float(np.clip(22 + 5 * z + rng.normal(0, 2), 1, 50)), 1) if cg else ""
    mem = round(float(np.clip(21 + 5 * z + rng.normal(0, 2), 1, 50)), 1) if cg else ""
    summary = {"participantCode": code, "pf_age": age, "pf_eduYears": 9, "pf_digital": 1, "pf_tremor": 0,
               "phone": "010-0000-0000", "cog_orientation": 80, "cog_visuospatial": 70, "cog_executive": 80, "cog_language": 75,
               "logVersion": 5}
    raw = {"recordId": rid, "startedAt": iso(start), "durationMs": t + 2000, "version": 5,
           "device": {"maxTouch": 5, "vw": 1280, "vh": 800}, "touchCols": ["t", "id", "kind", "type", "x", "y", "w", "h"], "touch": [],
           "motionCols": ["t", "ax", "ay", "az"], "motion": [], "events": ev, "extra": {"summary": summary}}
    go = [r for r in rts]
    row = {"recordId": rid, "participantCode": code, "isoTime": iso(start + _dt.timedelta(minutes=12)), "phone": "010-0000-0000",
           "pf_age": age, "pf_eduYears": 9, "pf_digital": 1, "pf_tremor": 0,
           "sig_goRtMean": round(np.mean(go)), "sig_goRtSd": round(np.std(go, ddof=1)), "sig_goN": len(go), "sig_omission": 0,
           "sig_rtDrift": round(np.mean(rts2) / np.mean(rts), 3), "cd_n": 4, "cd_hits": sum(picks),
           "nb_n": 10, "nb_correct": sum(nb), "nb_errRate": round(1 - sum(nb) / 10, 3), "nb_rtMean": round(1300 - 150 * z),
           "rv_n": 4, "rv_dontKnow": 0, "rv_learned": 4, "rv_retained": sum(rv), "rv_sourceOk": rv[-1],
           "cog_orientation": 80, "cog_visuospatial": 70, "cog_executive": 80, "cog_language": 75,
           "cg_attention": att, "cg_memory": mem, "cg_brainAge": round(age + (22 - (att or 22)) * 0.5, 1) if cg else ""}
    return rid, row, raw


PEOPLE = {}


def make_people(n_real, prefix=""):
    PEOPLE.clear()
    for i in range(n_real):
        rid, row, raw = fake_person(i, f"{prefix}{i + 1:03d}")
        PEOPLE[rid] = (row, raw)
    for i, (code, cg) in enumerate([("T01", True), ("099", False)], start=n_real):   # 시험 기록, 코그메이트 미입력
        rid, row, raw = fake_person(i, code, cg)
        PEOPLE[rid] = (row, raw)


CALLS = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        CALLS.append(q.get("action"))
        if q.get("key") != FAKE_KEY:
            body = {"ok": False, "error": "열쇠가 맞지 않습니다."}
        elif q.get("action") == "sync":
            body = {"ok": True, "rows": [r for r, _ in PEOPLE.values()],
                    "raws": [{"recordId": rid, "code": r["participantCode"]} for rid, (r, _) in PEOPLE.items()] + [{"recordId": "../bad"}]}
        elif q.get("action") == "raw":
            p = PEOPLE.get(q.get("id"))
            body = p[1] if p else {"ok": False, "error": "원시 기록이 없습니다"}
        else:
            body = {"ok": False}
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_port}/exec"


def run(*args):
    r = subprocess.run([sys.executable, *args], cwd=SERVER, capture_output=True, text=True, env=os.environ.copy())
    return r.returncode, r.stdout + r.stderr


def set_env(**kv):
    (TMP / "fake.env").write_text("".join(f"{k}={v}\n" for k, v in kv.items()), encoding="utf-8")


def make_xlsx(real_rid_overlap):
    """가짜 시트 내보내기 (한글 제목). 빼야 할 기록ID 4개, 코그메이트 0·빈칸, 실제와 겹치는 줄 포함"""
    import openpyxl
    from commind_ai.sheet import header_map
    k2h = {v: k for k, v in header_map().items()}
    rows = []
    for i in range(14):
        _, row, _ = fake_person(500 + i, f"S{i:02d}")
        rows.append(row)
    for j, rid in enumerate(["mww3i23c-h9vlsg", "mww3mram-avjnde", "mww42sjy-qtg7n0", "mwwwzpcw-44z7gq"]):
        rows[j]["recordId"] = rid
    rows[4]["cg_attention"] = 0
    rows[5]["cg_attention"] = ""
    rows[6]["recordId"] = real_rid_overlap
    keys = list(dict.fromkeys(k for r in rows for k in r))
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "시트1"
    ws.append([k2h.get(k, k) for k in keys])
    for r in rows:
        ws.append([r.get(k) for k in keys])
    wb.save(TMP / "data" / "commind-research.xlsx")
    return 14 - 4 - 2 - 1


# ====================================================================== 시험
print(f"임시 폴더: {TMP}")
print("1) 열쇠 없음 → '열쇠 없음'만 남기고 멈춤")
code, out = run("sync.py")
st = json.loads((TMP / "data" / "sync" / "status.json").read_text())
check(code == 0 and "열쇠 없음" in out and st["ok"] is False and "열쇠 없음" in st["message"], "열쇠 없음 표시")
check(CALLS == [], "열쇠가 없으면 웹앱에 접속하지 않음")

print("2) 첫 버전 (가상 생성 + 가상 시트, 실제 0명)")
make_people(12)
first_real = next(iter(PEOPLE))
n_sheet_expected = make_xlsx(first_real)
code, out = run("update_model.py", "--trigger", "시험")
print("   " + out.strip().replace("\n", "\n   "))
h = json.loads((TMP / "models" / "history.json").read_text())
check(code == 0 and len(h) == 1 and h[0]["version"] == 1, "v1 생성")
# 실제와 겹치는 줄은 실제가 아직 없으므로 이때는 가상 시트에 들어감
check(h[0]["n_virtual_gen"] == 100 and h[0]["n_virtual_sheet"] == n_sheet_expected + 1 and h[0]["n_real"] == 0,
      f"가상 생성 100 + 시트 {n_sheet_expected + 1} (지정 기록ID 4·코그메이트 0/빈칸 2 제외), 실제 0")
check(h[0]["perf"] is None and "측정 전" in h[0]["perf_status"], "실제 0명 → 성능 측정 전 (가상 숫자 없음)")
card = json.loads((TMP / "models" / "commind_card.json").read_text())
check(all(t.get("perf") is None and "compare" not in t for t in card["targets"].values()), "모델 카드에 가상으로 잰 성능 숫자 없음")
check((TMP / "models" / "versions" / "commind_v001.joblib").exists(), "버전별 모델 파일 보관")

code, out = run("update_model.py")
check("늘지 않아" in out and len(json.loads((TMP / "models" / "history.json").read_text())) == 1, "실제가 그대로면 새 버전 안 만듦")

print("3) 틀린 열쇠 → 멈춤, 열쇠는 어디에도 안 남음")
set_env(SYNC_KEY="wrong-key-000000000000000", SYNC_URL=URL)
code, out = run("sync.py")
st_txt = (TMP / "data" / "sync" / "status.json").read_text()
check(code == 1 and "열쇠가 맞지 않습니다" in st_txt and "wrong-key" not in st_txt and "wrong-key" not in out, "틀린 열쇠 처리")

print("4) 가짜 응답으로 동기화")
set_env(SYNC_KEY=FAKE_KEY, SYNC_URL=URL)
CALLS.clear()
code, out = run("sync.py")
print("   " + out.strip())
raws = sorted(p.stem for p in (TMP / "data" / "sync" / "raw").glob("*.json"))
check(code == 0 and len(raws) == 14, "원시 기록 14건 저장 (이상한 기록ID '../bad' 는 무시)")
check(FAKE_KEY not in out and FAKE_KEY not in (TMP / "data" / "sync" / "status.json").read_text(), "열쇠가 출력·상태 파일에 없음")
alltxt = "".join(p.read_text() for p in (TMP / "data" / "sync").rglob("*.json"))
check("010-0000-0000" not in alltxt and '"phone"' not in alltxt, "전화번호 저장 안 함")
feats = json.loads((TMP / "data" / "sync" / "features.json").read_text())
preds = json.loads((TMP / "data" / "sync" / "predictions.json").read_text())
check(len(feats) == 14 and len(preds) == 14 and all(p["version"] == 1 for p in preds.values()), "지표 추출 + 지금 모델(v1)로 예측")
f0 = feats[first_real]
check(f0.get("B01_신호등_반응시간_ms") and f0.get("N01_1back_오답률") is not None, "원시 기록에서 B01·N01 지표 계산")

CALLS.clear()
code, out = run("sync.py")
check(code == 0 and CALLS.count("raw") == 0 and "새 원시 기록 0건" in out, "두 번째 동기화: 새 기록ID만 받음 (원시 기록 다시 안 받음)")

print("5) 시트 칸 → 지표 변환기가 원시 기록 지표와 비슷한지")
from commind_ai.sheet import features_from_sheet
row = PEOPLE[first_real][0]
fs = features_from_sheet(row)
for c in ("B01_신호등_반응시간_ms", "B02_신호등_반응시간_변동계수", "D01_반응저하비_2회차대1회차", "B23_표지판기억_오류",
          "N01_1back_오답률", "M02_기억유지_실패율", "M05_출처기억_실패"):
    a, b = fs[c], f0[c]
    check(abs(a - b) <= 0.02 * max(1, abs(b)), f"{c}: 시트 {a:.3f} ≈ 원시 {b:.3f}")
check(np.isnan(fs["B16_기울기변동성_도"]) and np.isnan(fs["C01_불안정시_정확도저하비"]), "못 만드는 지표(B16, C01)는 빈칸 → 모델이 중간값으로 채움")

print("6) 실제 12명 → 새 버전 v2, 실제 데이터로만 성능")
code, out = run("update_model.py", "--trigger", "시험")
print("   " + out.strip().replace("\n", "\n   "))
h = json.loads((TMP / "models" / "history.json").read_text())
check(len(h) == 2 and h[1]["n_real"] == 12, "실제 12명 (T 시험 1명·코그메이트 미입력 1명 제외)")
check(h[1]["n_virtual_sheet"] == n_sheet_expected, f"실제와 겹치는 시트 줄은 가상에서 빠짐 (시트 {n_sheet_expected})")
check(h[1]["perf"] and h[1]["perf"]["attention"]["n"] == 12, "성능은 실제 12명 LOOCV")
check("sens_c" in h[1]["perf"]["attention"] and "spec_c" in h[1]["perf"]["memory"], "성능에 등급 C 기준 민감도·특이도 기록")

print("7) 시연 화면 API")
from fastapi.testclient import TestClient
set_env(SYNC_KEY=FAKE_KEY, SYNC_URL=URL)   # 비밀번호 없음
import app as appmod
c = TestClient(appmod.app)
hj = c.get("/api/health").json()
check(hj["model"]["version"] == 2 and hj["model"]["n_real"] == 12 and hj["real_allowed"] is False, "health: v2, 가상/실제 수")
r = c.get("/api/records").json()
check(r["locked"] is True and "records" not in r, "비밀번호 없으면 현장 기록 안 보임")
check(all(p["source"] != "real" for p in c.get("/api/people").json()), "비밀번호 없으면 학습 데이터의 실제 참여자도 안 보임")
check(c.get("/api/oof").json()["n_real"] == 0, "비밀번호 없으면 실제 산점도도 안 보임")
check(c.get("/api/compare?kind=real").json()["locked"] is True, "비밀번호 없으면 실제 비교도 안 보임")
set_env(SYNC_KEY=FAKE_KEY, SYNC_URL=URL, COMMIND_PASSWORD="test-pass")
check(c.get("/api/health").status_code == 401, "비밀번호를 걸면 비밀번호 없이는 401")
c.auth = ("commind", "test-pass")
r = c.get("/api/records").json()
check(r["locked"] is False and len(r["records"]) == 14, "비밀번호 맞으면 현장 기록 14건")
t = [x for x in r["records"] if x["participantCode"] == "T01"]
check(t and t[0]["test"] is True and not t[0]["in_training"], "T 번호 → '시험' 표시, 학습에는 안 씀")
check(all(x["pred"] and x["pred"]["version"] == 2 for x in r["records"]), "목록 예측이 지금 모델(v2) 기준으로 바뀜")
one = c.post(f"/api/score/record/{first_real}?report_=false").json()
check(one["cv"] is not None and one["model_info"]["n_real"] == 12, "학습에 쓴 사람은 그 사람을 빼고 학습한 예측(교차검증)")
hist = c.get("/api/history").json()
check(len(hist["history"]) == 2 and "log" not in hist["history"][0], "업데이트 기록 API")
check(c.get("/api/oof").json()["n_real"] == 12, "산점도는 실제 12명만")
check(c.get("/").status_code == 200, "시연 화면 열림")
cr = c.get("/api/compare?kind=real").json()
check(cr["n"] == 12 and cr["targets"]["attention"]["metrics"]["n"] == 12 and len(cr["people"]) == 12, "비교 대시보드: 실제 12명 지표")
cv = c.get("/api/compare?kind=virtual").json()
check(cv["n"] == 107 and all(not p["id"].startswith("0") for p in cv["people"]), "비교 대시보드: 가상 시연에는 실제가 섞이지 않음")
check(c.get("/dashboard").status_code == 200, "비교 대시보드 화면 열림")
m = cv["targets"]["attention"]["metrics"]; cc = m["c_counts"]
check(abs(m["sens_c"] - cc["tp"] / (cc["tp"] + cc["fn"])) < 1e-9 and abs(m["spec_c"] - cc["tn"] / (cc["tn"] + cc["fp"])) < 1e-9
      and sum(cc.values()) == cv["targets"]["attention"]["n"], "민감도·특이도 계산 (C 기준)")
check(cv["labels"]["B23_표지판기억_오류"] == "B23 카드 기억 오류", "B23 이름: 카드 기억 오류")
u = c.post("/api/model/update").json()
import time
for _ in range(120):
    s = c.get("/api/model/update").json()
    if not s["running"]:
        break
    time.sleep(1)
check(s["result"] and s["result"]["made"] is False and "늘지 않아" in s["result"]["message"], "화면 버튼: 실제가 그대로면 새 버전 안 만듦")

print("8) 실제 50명 이상이어도 가상은 함께 학습 (원칙 1)")
make_people(52)
code, out = run("sync.py")
code, out = run("update_model.py", "--trigger", "시험")
print("   " + out.strip().replace("\n", "\n   "))
h = json.loads((TMP / "models" / "history.json").read_text())
check(h[-1]["n_real"] == 52 and h[-1]["n_virtual"] > 0 and not h[-1]["real_only"], "실제 52명 + 가상 함께 (자동 제외 안 함)")
time.sleep(1.1)
check(c.get("/api/health").json()["model"]["version"] == 3, "서버가 새 모델 파일을 알아서 다시 읽음")

print("9) build_training.py: 실제로 인정하지 않는 줄은 빼고 이유를 보여 줌")
import csv
raw_dir = TMP / "raw9"
raw_dir.mkdir()
make_people(12)
items = list(PEOPLE.items())
for rid, (_, raw) in items[:-1]:                     # 마지막 사람은 원시 기록 없음 (시트에 손으로 넣은 줄처럼)
    (raw_dir / f"{rid}.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
rows9 = [dict(r) for _, (r, _) in items]
rows9[1]["isoTime"] = iso(T0 + _dt.timedelta(days=3))          # 기록ID 시각과 3일 차이
rows9[2]["isoTime"] = iso(T0 - _dt.timedelta(days=1))          # 저장이 시작보다 앞섬
hand = dict(rows9[3], recordId="manual-row-01", participantCode="201")   # 기록ID가 시각이 아님 + 원시 기록 없음
rows9.append(hand)
sheet_csv = TMP / "sheet9.csv"
with sheet_csv.open("w", newline="", encoding="utf-8") as fh:
    keys = list(dict.fromkeys(k for r in rows9 for k in r))
    w = csv.DictWriter(fh, keys)
    w.writeheader()
    w.writerows(rows9)
feat_csv, out_csv = TMP / "feat9.csv", TMP / "train9.csv"
code, out = run(str(SERVER.parent / "analysis" / "extract_features.py"), str(raw_dir), "-o", str(feat_csv))
check(code == 0, "원시 기록 → 지표 표")
code, out = run("build_training.py", str(feat_csv), str(sheet_csv), "-o", str(out_csv))
print("   " + out.strip().replace("\n", "\n   "))
check(code == 0 and "4줄 학습에서 뺌" in out, "실제 인정 검사: 4줄 뺌")
check("원시 기록 없음: 2줄" in out and "0~60분 밖: 2줄" in out and "기록ID 시각을 읽을 수 없음: 1줄" in out, "뺀 이유와 줄 수 표시")
import pandas as _pd
t9 = _pd.read_csv(out_csv, dtype=str)
bad = {rows9[i]["recordId"] for i in (1, 2)} | {items[-1][0], "manual-row-01"}
check(not (set(t9["기록ID"]) & bad), "뺀 기록ID가 학습 표에 없음")
from commind_ai.dataset import record_id_time
check(record_id_time("mww3i23c-h9vlsg").year == 2026 and record_id_time("manual-row-01") is None, "기록ID 시각 읽기")

print("10) 외부 검증: v(가상만)로 P 번호 실제 기록을 재학습 없이 예측 → 검증한 기록만 재학습 (원칙 1 ③→④)")
os.environ["COMMIND_REQUIRE_VALIDATION"] = "1"
import pandas as _pd
vp = TMP / "data" / "virtual_profiles_모의연구_가상50.csv"
_pd.read_csv(TMP / "data" / "virtual_training.csv").head(50).to_csv(vp, index=False)   # 가짜 '가상 50'
make_people(12, prefix="P")      # P001~P012, T01(시험), 099(코그메이트 없음)
_rid, _row, _raw = fake_person(40, "P013")    # 자동 입력 프로그램 기록 (기기 SM-T870) → 학습·검증 모두에서 빠져야 함
_raw["device"]["ua"] = "Mozilla/5.0 (Linux; Android 12; SM-T870) Chrome/120"
PEOPLE[_rid] = (_row, _raw)
code, out = run("sync.py")
check(code == 0, "P 번호 가짜 기록 동기화")
code, out = run("train.py", "--data", str(vp), "--source", "virtual", "--note", "시험: 가상 50")
check(code == 0 and "가상 50명 + 실제 0명" in out, "가상만 학습한 버전 만듦")
vv = json.loads((TMP / "models" / "history.json").read_text())[-1]["version"]
code, out = run("update_model.py", "--trigger", "시험")
check("외부 검증을 안 한 실제 기록 12줄" in out and "만들지 않았어요" in out, "검증 전 재학습: 경고하고 실제 기록을 넣지 않음 (12줄)")
check("자동 입력 기록(SM-T870): 1줄" in out, "자동 입력 기록(SM-T870)은 빼고 뺀 수를 로그에 남김")
code, out = run("validate_external.py", "--version", str(vv), "--dry-run")
check(code == 0 and "P013" not in out.split("사람별")[1] and "검증 마침 표시는 남기지 않았" in out
      and not (TMP / "data" / "validation" / "validated.json").exists(), "--dry-run: 결과만, 표시 안 남김")
code, out = run("validate_external.py", "--version", str(vv))
print("   " + out.strip().replace("\n", "\n   "))
check(code == 0 and "사람별 (12명)" in out and "P007:" in out and "P013:" not in out, "v 재학습 없이 P 번호 12명 예측 (P007 포함, 자동 입력 P013 제외)")
check("등급 일치" in out and "뇌 나이: r" in out, "집중력·기억력·뇌 나이 r, 평균 오차, 등급 일치")
vd = TMP / "data" / "validation"
csvs = list(vd.glob(f"external_v{vv:03d}_*.csv"))
t10 = _pd.read_csv(csvs[0], dtype={"participantCode": str})
check(len(t10) == 12 and {"pred_attention", "cg_attention", "pred_grade_attention", "cg_grade_attention",
                          "pred_memory", "cg_memory", "pred_brainAge", "cg_brainAge"} <= set(t10.columns), "사람별 CSV (data/validation/)")
check(len(json.loads((vd / "validated.json").read_text())) == 12, "검증 마침 12건 기록")
code, out = run("validate_external.py", "--version", str(vv), "--dry-run")
check("이미 외부 검증을 마친 기록 제외 12" in out and "검증할 실제 기록이 없습니다" in out, "이미 검증한 기록은 다시 예측하지 않음 (새 기록만)")
code, out = run("update_model.py", "--trigger", "시험")
print("   " + out.strip().replace("\n", "\n   "))
h = json.loads((TMP / "models" / "history.json").read_text())[-1]
check(h["version"] == vv + 1 and h["n_real"] == 12 and h["n_virtual"] == 50 and "가상(모의 연구 가상 50)" in out,
      "검증 뒤 재학습: 가상 50 + 검증한 실제 12 → 새 버전")
code, out = run("validate_external.py", "--version", str(vv + 1))
check("이 모델 학습에 이미 쓴 사람 제외 12" in out and "검증할 실제 기록이 없습니다" in out, "학습에 쓴 사람은 외부 검증 대상 아님")

srv.shutdown()
shutil.rmtree(TMP)
print(f"\n모두 통과 ({ok_count}개). 임시 폴더 지움.")
