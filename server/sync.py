#!/usr/bin/env python3
"""구글 시트 → 집 PC 자동 동기화 (5분마다 타이머로 실행)

    python3 sync.py

1) Apps Script 웹앱에 action=sync 로 시트 기록(전화번호 없음)과 원시 기록 목록을 받음
   → data/sync/rows.json (코그메이트 점수가 나중에 입력되므로 시트 기록은 매번 최신으로 덮어씀)
2) 아직 없는 기록ID 의 원시 기록만 action=raw 로 받아 data/sync/raw/<기록ID>.json 에 저장
3) 새 원시 기록 → 지표 추출 (data/sync/features.json)
4) 지금 모델로 예측 (data/sync/predictions.json) → 시연 화면 '현장 기록' 목록에 바로 나옴

- 비밀 열쇠: server/.env 의 SYNC_KEY. 없으면 '열쇠 없음'만 남기고 멈춤.
- 웹앱 주소: server/.env 의 SYNC_URL, 없으면 ../index.html 의 googleScriptURL.
- 열쇠가 든 주소는 화면·기록 어디에도 쓰지 않습니다 (오류도 종류만 적음).
- 집 PC를 인터넷에 열지 않습니다. 집 PC가 먼저 가져가는 방식만 씁니다.
"""
import datetime as dt
import re
import sys

import httpx

from commind_ai import envfile, paths, records

MAX_RAW_PER_RUN = 40          # 한 번에 받을 원시 기록 수 (나머지는 다음 차례에)
ID_OK = re.compile(r"^[A-Za-z0-9_-]{4,80}$")


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def status(ok: bool, message: str, **extra):
    prev = records.read_json(paths.SYNC_STATUS, {})
    st = {"ok": ok, "message": message, "at": now(), **extra}
    if ok:
        st["last_ok_at"] = st["at"]
    elif prev.get("last_ok_at"):
        st["last_ok_at"] = prev["last_ok_at"]
    records.write_json(paths.SYNC_STATUS, st)
    print(("동기화: " if ok else "동기화 멈춤: ") + message)
    return st


def web_app_url() -> str:
    u = envfile.get("SYNC_URL")
    if u:
        return u
    txt = (paths.ROOT / "index.html").read_text(encoding="utf-8")
    m = re.search(r'googleScriptURL:\s*"([^"]+)"', txt)
    return m.group(1) if m else ""


def url_allowed(u: str) -> bool:
    return u.startswith("https://") or u.startswith("http://127.0.0.1") or u.startswith("http://localhost")


def get_json(client, url, params):
    """열쇠가 든 주소가 오류 문장에 섞이지 않게 오류는 종류만 돌려줌"""
    try:
        r = client.get(url, params=params)
    except httpx.HTTPError as e:
        raise RuntimeError(f"연결 실패 ({type(e).__name__})") from None
    if r.status_code != 200:
        raise RuntimeError(f"웹앱 응답 {r.status_code}")
    try:
        return r.json()
    except ValueError:
        raise RuntimeError("웹앱이 JSON 이 아닌 답을 줌 (웹앱 배포·권한 확인)") from None


def strip_phone(obj):
    if isinstance(obj, dict):
        return {k: strip_phone(v) for k, v in obj.items() if k != "phone"}
    if isinstance(obj, list):
        return [strip_phone(x) for x in obj]
    return obj


def extract_new():
    """원시 기록은 있는데 지표가 없는 것 → 지표"""
    from commind_ai.features import extract
    feats = records.read_json(paths.SYNC_FEATURES, {})
    new, bad = 0, 0
    for p in sorted(paths.RAW.glob("*.json")):
        rid = p.stem
        if rid in feats:
            continue
        try:
            feats[rid] = records.clean(extract(str(p)))
            new += 1
        except Exception as e:          # 깨진 파일이 있어도 나머지는 계속
            bad += 1
            print(f"  지표 추출 실패 {rid}: {type(e).__name__}", file=sys.stderr)
    if new:
        records.write_json(paths.SYNC_FEATURES, feats)
    return new, bad


def predict_all():
    """지금 모델 버전으로 아직 예측하지 않은 기록 예측"""
    import joblib
    if not paths.CURRENT_MODEL.exists():
        return 0
    m = joblib.load(paths.CURRENT_MODEL)["model"]
    ver = m.card.get("version")
    preds = records.read_json(paths.SYNC_PRED, {})
    feats = records.read_json(paths.SYNC_FEATURES, {})
    n = 0
    for row in records.row_list():
        rid = row["recordId"]
        if rid in preds and preds[rid].get("version") == ver and preds[rid].get("from_raw") == (rid in feats):
            continue
        f, from_raw = records.features_for(rid, row, feats)
        try:
            p = records.compact(m.predict(f), ver)
        except Exception as e:
            print(f"  예측 실패 {rid}: {type(e).__name__}", file=sys.stderr)
            continue
        p.update({"from_raw": from_raw, "at": now()})
        preds[rid] = records.clean(p)
        n += 1
    if n:
        records.write_json(paths.SYNC_PRED, preds)
    return n


def main() -> int:
    key = envfile.get("SYNC_KEY")
    if not key:
        status(False, "열쇠 없음 (server/.env 의 SYNC_KEY)")
        return 0
    url = web_app_url()
    if not url_allowed(url):
        status(False, "웹앱 주소가 없거나 https 가 아님")
        return 1
    paths.RAW.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, follow_redirects=True) as c:
        try:
            d = get_json(c, url, {"action": "sync", "key": key})
        except RuntimeError as e:
            status(False, str(e))
            return 1
        if not d.get("ok"):
            status(False, "웹앱: " + str(d.get("error") or "알 수 없는 오류")[:200])
            return 1
        rows = [strip_phone(r) for r in d.get("rows", []) if isinstance(r, dict) and r.get("recordId")]
        records.write_json(paths.SYNC_ROWS, rows)

        have = {p.stem for p in paths.RAW.glob("*.json")}
        want = []
        for x in d.get("raws", []):
            rid = str(x.get("recordId") or "")
            if ID_OK.match(rid) and rid not in have and rid not in want:
                want.append(rid)
        got, failed = 0, []
        for rid in want[:MAX_RAW_PER_RUN]:
            try:
                raw = get_json(c, url, {"action": "raw", "key": key, "id": rid})
            except RuntimeError as e:
                failed.append(f"{rid}: {e}")
                continue
            if not isinstance(raw, dict) or raw.get("ok") is False or "events" not in raw:
                failed.append(f"{rid}: {str((raw or {}).get('error', '원시 기록 형식이 아님'))[:80]}")
                continue
            records.write_json(paths.RAW / f"{rid}.json", strip_phone(raw))
            got += 1

    n_feat, n_bad = extract_new()
    n_pred = predict_all()
    n_test = sum(1 for r in rows if records.is_test(r))
    msg = f"시트 기록 {len(rows)}건(시험 {n_test}) · 새 원시 기록 {got}건 · 지표 {n_feat}건 · 예측 {n_pred}건"
    if len(want) > MAX_RAW_PER_RUN:
        msg += f" · 남은 원시 기록 {len(want) - MAX_RAW_PER_RUN}건은 다음 차례에"
    status(True, msg, n_rows=len(rows), n_raw=len(have) + got, new_raw=got, failed=failed[:10], extract_failed=n_bad)
    for f in failed[:10]:
        print("  원시 기록 못 받음 " + f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
