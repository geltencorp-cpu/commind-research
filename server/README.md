# 콤마인드 AI 서버 (우리 서버에서 돌리는 자체 AI)

태블릿 앱이 남긴 **원시 행동 기록**을 받아 우리 서버 안에서만 계산합니다. 외부 AI 서비스로 데이터를 보내지 않습니다.

```
원시 기록(JSON) → ① 지표 추출 → ② 예측 AI(자체 학습) → ③ 점수·근거 → ④ 리포트 에이전트(올라마 로컬 언어모델)
                                      ↑ 학습할 때 정답: 코그메이트 점수
```

| 단계 | 하는 일 | 파일 |
|---|---|---|
| ① 지표 추출 | 원시 기록 → B01·N01·D01·M02 등 지표 | `../analysis/extract_features.py` |
| ② 예측 AI | 지표 + 기본정보(보정) → 코그메이트 척도의 주의·집중력·기억력(0~50), 뇌 나이 | `commind_ai/model.py` |
| ③ 근거 | 사람마다 어떤 지표가 점수를 올리고 내렸는지 (XGBoost SHAP 값 / 선형 기여도) | 〃 |
| ④ 리포트 | 예측 숫자와 근거만 받아 쉬운 말로 설명. 안전장치가 다른 숫자·병명·진단 표현을 걸러 냄 | `commind_ai/report.py` |

- **모델 고르기**: 릿지(규제 선형회귀)와 XGBoost를 '한 명씩 빼고 확인(LOOCV)'으로 비교해 평균 오차가 작은 쪽을 자동으로 고릅니다. 데이터가 적을 때는 단순한 모델이, 많아지면 XGBoost가 뽑힐 수 있습니다.
- **뇌 나이**: 나이 + 두 예측 점수. 학습에 쓰지 않은 사람 기준의 예측 점수(교차검증 예측)로 학습해 성능이 부풀려지지 않게 했습니다.
- **언어모델은 점수를 계산하지 않습니다.** 숫자를 지어낼 수 있기 때문입니다. 계산은 ② 예측 AI가 하고, 언어모델은 설명만 합니다. 올라마가 꺼져 있으면 기본 문장(규칙)으로 리포트가 나옵니다.
- 화면에서 **올린 파일은 저장하지 않습니다.** 계산이 끝나면 사라집니다. (자동 동기화로 받은 기록은 `data/sync/` 에 저장, 저장소에는 올리지 않음)

## 우분투(26.10)에 설치

### 한 번에 설치 (추천)
```bash
git clone https://github.com/geltencorp-cpu/commind-research.git ~/commind-research
bash ~/commind-research/server/setup_ubuntu.sh --service
```
패키지 → 파이썬 환경 → 시연 모델 → 올라마·언어모델 → 자동 실행 등록 → 점검까지 차례로 합니다. 중간에 관리자 비밀번호(sudo)를 물을 수 있습니다.
마지막의 `[점검 결과 시작] ~ [점검 결과 끝]`을 복사해 두면 문제를 찾기 쉽습니다.

### 직접 하나씩 설치

```bash
# 1. 기본 도구
sudo apt update && sudo apt install -y python3-venv git curl

# 2. 코드 받기 (/opt 아래에 둘 경우)
sudo git clone https://github.com/geltencorp-cpu/commind-research.git /opt/commind-research
sudo chown -R $USER /opt/commind-research
cd /opt/commind-research/server

# 3. 파이썬 환경
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

# 4. 시연용 모델 만들기 (가상 100명, 모의 연구 – 가상 데이터)
python3 make_virtual_training.py -n 100 -o data/virtual_training.csv
python3 train.py --data data/virtual_training.csv --source virtual --note "시연용 가상 100명"

# 5. 올라마 + 한국어 언어모델
curl -fsSL https://ollama.com/install.sh | sh
ollama pull exaone3.5:7.8b          # 약 4.8GB. 메모리가 적으면 exaone3.5:2.4b

# 6. 실행 → 같은 와이파이의 다른 기기에서 http://서버IP:8000 접속
uvicorn app:app --host 0.0.0.0 --port 8000
```

- 언어모델 바꾸기: `OLLAMA_MODEL=exaone3.5:2.4b uvicorn app:app ...`
- **라이선스**: EXAONE 3.5는 비상업(NC) 라이선스입니다. 졸업 작품·연구에는 쓸 수 있지만, 회사 서비스로 팔 때는 상업 이용이 허락된 모델로 바꾸고 라이선스를 확인하세요.
- 파이썬 버전 때문에 4단계 설치가 실패하면 `uv`로 파이썬 3.12 환경을 만들어 설치하세요.
- 그래픽카드가 없어도 돌아가지만 리포트 한 번에 수십 초 걸릴 수 있습니다.

### 컴퓨터를 켜면 자동 실행
```bash
sudo cp commind-ai.service /etc/systemd/system/     # 안의 User= 를 내 사용자 이름으로 고치기
sudo systemctl daemon-reload && sudo systemctl enable --now commind-ai
```
올라마는 설치할 때 자동 실행으로 등록됩니다.

## 리포트 언어모델 고르기

```bash
OLLAMA_MODEL=qwen2.5vl:7b python3 report_eval.py -n 20     # 가상 참여자 20명으로 시험
```
안전장치 통과율, 걸린 이유, 걸린 시간을 보여 주고 글 전체를 `data/report_eval_<모델>.md`에 저장합니다.
치매안심센터 상담 안내는 언어모델이 쓰지 않고, 등급 C가 있을 때 프로그램이 문장 끝에 직접 덧붙입니다.

## 시연 화면 (http://서버IP:8000)

- 왼쪽에서 참여자를 누르면 **그 사람을 빼고 학습한 모델의 예측**과 코그메이트 실제 점수를 나란히 보여 줍니다.
- 앱 원시 기록 파일(드라이브 `COMMIND_원시기록` 폴더의 JSON)을 올리면 바로 예측하고 리포트를 씁니다.
- 7개 능력: 주의력·집중력·기억력은 **AI 예측**, 지남력·시공간·집행기능·언어는 앱의 **규칙 점수(검증 전)** 로 표시됩니다.
- 왼쪽 위 **현장 기록**: 자동 동기화로 받은 기록과 지금 모델의 예측 (접속 비밀번호를 정했을 때만 보임)
- 모델 카드: 학습 데이터(가상 ○명 + 실제 ○명), 고른 모델, 성능(실제 데이터로만, 실제 10명 전에는 '측정 전'), 중요 지표
- API 문서: http://서버IP:8000/docs

## 시트 자동 동기화 (5분마다)

태블릿 → 구글 시트·드라이브 → **집 PC가 5분마다 가져감** (`sync.py`). 집 PC는 인터넷에 열지 않습니다.

1. `server/.env` 에 두 줄을 직접 넣습니다 (이 파일은 저장소에 올라가지 않음. 채팅·커밋에 쓰지 않기).
   ```
   SYNC_KEY=Apps Script 스크립트 속성 SYNC_KEY 와 같은 값 (20자 이상)
   COMMIND_PASSWORD=시연 화면 접속 비밀번호
   ```
   - 열쇠가 없으면 동기화는 "열쇠 없음"만 남기고 멈춥니다.
   - 접속 비밀번호가 없으면 실제 어르신 기록은 화면에 나오지 않습니다 (CLAUDE.md 원칙 8). 비밀번호를 넣으면 화면을 열 때 묻습니다 (아이디 칸은 아무거나).
   - 웹앱 주소는 `../index.html` 의 `googleScriptURL` 을 씁니다. 다른 주소를 쓰려면 `.env` 에 `SYNC_URL=…`.
2. 자동 실행 등록 (관리자 비밀번호 필요 없음): `bash install_timers.sh`
   - `commind-sync.timer` 5분마다 `sync.py`: 시트 기록(전화번호 없음) → 새 기록ID 의 원시 기록만 받기 → 지표 → 지금 모델로 예측
   - `commind-retrain.timer` 매일 03:17 `update_model.py`: 실제 데이터가 늘었을 때만 새 버전
   - 상태: `systemctl --user list-timers` / 로그: `journalctl --user -u commind-sync -n 30`
3. 받은 것은 `data/sync/` 에 쌓입니다 (`rows.json` 시트 기록, `raw/` 원시 기록, `features.json`, `predictions.json`, `status.json`).
   원시 기록이 아직 없는 기록은 시트 칸으로 지표를 계산해 예측합니다 (화면에 '시트값' 표시).
4. 참여번호가 T로 시작하면 화면에 **시험** 표시만 하고 학습에서는 뺍니다.

## AI 모델 업데이트 (버전 기록)

```bash
python3 update_model.py            # 실제 데이터가 늘었을 때만 새 버전 (하루 한 번 자동 + 화면 '지금 다시 학습' 버튼과 같음)
python3 update_model.py --force    # 실제가 그대로여도 새 버전 (예: data/commind-research.xlsx 를 새로 넣었을 때)
```

- **학습 데이터** = 실제(동기화, **외부 검증을 마친 기록만**) + 가상. 가상은 `data/virtual_profiles_모의연구_가상50.csv`(모의 연구 가상 50, v2 학습 데이터)가 있으면 그것만, 없으면 `make_virtual_training.py` 100명 + `data/commind-research.xlsx` 시트1.
  - 실제 한 명 = 가상 5명 무게 (`config.REAL_WEIGHT`). 실제가 늘어도 **가상은 자동으로 빼지 않고 함께 학습**합니다 (CLAUDE.md 원칙 1). 실제로 인정하는 줄은 드라이브 원시 기록이 있고 기록ID 시각이 검사 시각과 0~60분 안에서 맞는 줄뿐이며, 뺀 줄 수와 이유가 학습 기록에 나옵니다.
  - 시트 엑셀은 원시 기록이 없어 시트 칸 → 지표 변환기(`commind_ai/sheet.py`)로 계산합니다. 못 만드는 지표(B05 머뭇거림, B16 기울기, C01)는 중간값.
  - 빼는 줄: 지정 기록ID 4개(`config.EXCLUDE_RECORD_IDS`), 코그메이트 집중력 빈칸·0, 실제 데이터와 겹치는 기록ID.
- **성능(r, 평균 오차, 등급 일치)은 실제 데이터 LOOCV 로만** 잽니다 (실제 한 명을 빼고 학습 → 그 사람 예측). 실제 10명 미만이면 "측정 전". 가상으로 잰 숫자는 어디에도 성능으로 내보내지 않습니다.
- 버전마다 `models/versions/commind_vNNN.joblib` 로 보관하고 `models/history.json` 에 버전·날짜·가상 수·실제 수·성능을 적습니다. 지금 모델은 `models/commind.joblib` (서버가 바뀐 것을 알아서 다시 읽음).
- 시연 화면 아래 **AI 모델 업데이트 기록**: 버전 카드(가상/실제 수 막대), 버전별 성능 막대, 지금 모델 "가상 ○명 + 실제 ○명".
- 비교 대시보드: `http://서버IP:8000/dashboard` (콤마인드 AI 예측 vs 코그메이트: r·평균 오차·등급 일치, 산점도, 블랜드-알트만, 등급표, 중요 지표, 사람별 표). "실제 참여자" 탭은 접속 비밀번호를 건 뒤 실제 10명부터 숫자가 나오고, "가상 시연" 탭은 '모의 연구 – 가상 데이터' 표시와 함께 화면 모양만 보여 줌 (성능 아님).
- 열쇠 없이 하는 시험: `.venv/bin/python tests/test_offline.py` (가짜 응답·가짜 엑셀, 임시 폴더만 씀)

## 외부 검증 (보고서 흐름 ③ → ④, CLAUDE.md 원칙 1)

```bash
python3 validate_external.py --dry-run   # v2 로 예측·비교만 (검증 마침 표시 안 남김)
python3 validate_external.py             # v2 로 예측·비교 + 검증 마침 표시 → 이 기록들이 재학습(v3)에 들어감
python3 update_model.py                  # v3 = 가상 50 + 검증을 마친 실제
```

- 저장된 모델(기본 v2)을 **재학습 없이** 불러와, 실제 인정 검사를 통과한 **P 번호** 기록 중 학습에 쓰지 않은 사람만 예측합니다.
  지정 기록ID(`config.EXCLUDE_RECORD_IDS`), 그 모델 학습에 쓴 사람, **이미 외부 검증을 마친 기록**은 뺍니다 (다시 보려면 `--include-validated`).
  `config.PILOT_CODES` 는 2026-12-13 번호를 새로 매기면서 비웠습니다 (예전 P007 → 지금 T004, T 규칙으로 빠짐).
- **자동 입력 기록 제외**: 원시 기록 `device.ua` 에 `config.AUTO_INPUT_UA`(SM-T870)가 있으면 학습·검증에서 모두 뺍니다 (2026-12-10~11 자동 입력 프로그램).
  원시 기록을 매번 다 읽지 않도록 `data/sync/raw_ua.json` 에 기기 정보만 기억합니다. 손으로 할 때는 `build_training.py --raw-dir <원시 기록 폴더>`.
- 결과: 화면 + `data/validation/external_vNNN_시각.csv`(사람별 참여번호·예측·코그메이트·예측 등급·실제 등급) + 같은 이름 `.json`(r, 평균 오차, 등급 일치, 등급 C 민감도·특이도). **실제 데이터라 커밋하지 않습니다.**
- **검증 게이트**: 외부 검증을 안 한 실제 기록은 `update_model.py`(새벽 자동 재학습 포함)가 경고를 띄우고 학습에서 뺍니다.
  그래서 실제 기록이 동기화돼도 검증 전에 v3 가 만들어지지 않습니다. v3 이후 자동 업데이트(⑤)로 넘어갈 때 `server/.env` 에 `COMMIND_REQUIRE_VALIDATION=0` 을 넣으면 끕니다.

## 현장 데이터로 다시 학습 (손으로 내려받았을 때)

자동 동기화를 쓰면 필요 없습니다. 시트·드라이브를 직접 내려받았을 때만:

```bash
python3 ../analysis/extract_features.py ~/내려받은/COMMIND_원시기록 -o data/features.csv
# 구글 시트 첫 탭을 CSV로 내려받아 data/sheet.csv 로 저장
python3 build_training.py data/features.csv data/sheet.csv -o data/training.csv
python3 train.py --data data/training.csv --source real --note "현장 1차"   # 새 버전으로 기록됨
```
T로 시작하는 참여번호(진행자 시험), 코그메이트 집중력 0.0(검사 미완료), 같은 사람의 두 번째 검사는 자동으로 빠집니다.
학습 데이터 파일(`data/`)과 모델(`models/`)은 저장소에 올리지 않습니다.

## 여러 모델 비교 (라쏘 포함, AutoML 방식)

교수님 피드백(2026-12-21)에 따라, 지금 모델(릿지·XGBoost)과 같은 조건으로 15개 모델(기준선 포함)을 한꺼번에 비교합니다.
PyCaret 의 `compare_models()` 와 같은 생각이며, 성능은 **실제 데이터 LOOCV** 로만 잽니다. 지금 서버 모델은 바꾸지 않습니다.

```bash
cd server && .venv/bin/python compare_models.py      # 2~5분, 결과: data/model_compare.json (모델별 숫자만)
```

- 조건 A `same`: 주요 지표 + 보정 변수, 가상 + 실제(×5) 학습 → 지금 모델과 같은 조건
- 조건 B `allfeat`: 실제만, 원시 기록 지표 전체 + 보정 변수 → 라쏘가 스스로 고른 지표를 봄
- 화면: `http://<이 PC IP>:8000/models` (대시보드 위쪽 '여러 모델 비교 →'). 화면의 '지금 다시 비교' 버튼으로도 실행
- 비밀번호(COMMIND_PASSWORD)가 걸려 있을 때만 보입니다
