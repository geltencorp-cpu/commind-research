"""server/.env 읽기 (비밀 열쇠 SYNC_KEY, 접속 비밀번호 COMMIND_PASSWORD 등).

값은 어디에도 출력하지 않습니다. 파일이 없으면 빈 값.
"""
import os

from .paths import ENV_FILE


def read_env(path=None) -> dict:
    p = path or ENV_FILE
    out = {}
    try:
        text = p.read_text(encoding="utf-8")
    except (FileNotFoundError, PermissionError, IsADirectoryError):
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k.startswith("export "):
            k = k[7:].strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        out[k] = v
    return out


def get(name: str) -> str:
    """환경변수가 있으면 그것, 없으면 server/.env 의 값"""
    return (os.environ.get(name) or read_env().get(name, "")).strip()
