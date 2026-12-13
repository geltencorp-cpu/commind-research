"""파일 위치 한곳에 모음. 시험할 때는 환경변수로 다른 폴더를 쓰게 할 수 있음 (진짜 data/models 를 건드리지 않게)."""
import os
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1]
ROOT = SERVER.parent

DATA = Path(os.environ.get("COMMIND_DATA_DIR", SERVER / "data"))
MODELS = Path(os.environ.get("COMMIND_MODELS_DIR", SERVER / "models"))
ENV_FILE = Path(os.environ.get("COMMIND_ENV_FILE", SERVER / ".env"))

# 동기화로 받은 것 (어르신 데이터: 커밋 금지, server/data/ 는 .gitignore)
SYNC = DATA / "sync"
RAW = SYNC / "raw"                       # 원시 기록 JSON (기록ID.json)
SYNC_ROWS = SYNC / "rows.json"           # 시트 기록 (전화번호 없음, 매번 최신으로 덮어씀)
SYNC_FEATURES = SYNC / "features.json"   # 기록ID → 지표
SYNC_PRED = SYNC / "predictions.json"    # 기록ID → 지금 모델의 예측
SYNC_STATUS = SYNC / "status.json"       # 마지막 동기화 결과
RAW_UA = SYNC / "raw_ua.json"            # 기록ID → 원시 기록 device.ua (자동 입력 기록 검사용, 원시 기록을 매번 다 읽지 않으려고)

VIRTUAL_CSV = DATA / "virtual_training.csv"   # make_virtual_training 결과
# 모의 연구 가상 50 (analysis/make_virtual_profiles.py, v2 학습 데이터). 있으면 재학습의 가상 데이터로 이것만 씀
VIRTUAL_PROFILES = DATA / "virtual_profiles_모의연구_가상50.csv"
# 외부 검증 결과 (실제 데이터: 커밋 금지)
VALIDATION = DATA / "validation"
VALIDATED = VALIDATION / "validated.json"     # 기록ID → 검증한 모델 버전·시각
SHEET_XLSX = DATA / "commind-research.xlsx"   # 사용자가 넣는 시트 내보내기 (시트1)

CURRENT_MODEL = Path(os.environ.get("COMMIND_MODEL", MODELS / "commind.joblib"))
CURRENT_CARD = MODELS / "commind_card.json"
HISTORY = MODELS / "history.json"
VERSIONS = MODELS / "versions"
TRAIN_LOCK = MODELS / ".train.lock"
