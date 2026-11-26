#!/usr/bin/env bash
# 자동 실행 등록 (관리자 비밀번호 필요 없음: 사용자 systemd 타이머)
#
#   bash server/install_timers.sh            # 등록
#   bash server/install_timers.sh --remove   # 해제
#
# - commind-sync.timer    : 5분마다 sync.py (시트 → 집 PC 새 기록 가져오기 + 예측)
# - commind-retrain.timer : 하루 한 번 새벽 3시 17분 update_model.py (실제 데이터가 늘었을 때만 새 버전)
# 로그인하지 않아도 돌게 하려면 'loginctl enable-linger' 가 켜져 있어야 합니다 (이 PC는 켜져 있음).
# 상태 보기: systemctl --user list-timers  /  로그: journalctl --user -u commind-sync -n 30
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
UNIT_DIR="$HOME/.config/systemd/user"
PY="$HERE/.venv/bin/python"

if [ "${1:-}" = "--remove" ]; then
  systemctl --user disable --now commind-sync.timer commind-retrain.timer 2>/dev/null || true
  rm -f "$UNIT_DIR"/commind-sync.{service,timer} "$UNIT_DIR"/commind-retrain.{service,timer}
  systemctl --user daemon-reload
  echo "자동 실행 해제됨"
  exit 0
fi

mkdir -p "$UNIT_DIR"
cat > "$UNIT_DIR/commind-sync.service" <<EOF
[Unit]
Description=COMMIND 시트 동기화 (새 기록 가져오기 + 예측)
After=network-online.target
[Service]
Type=oneshot
WorkingDirectory=$HERE
ExecStart=$PY $HERE/sync.py
Nice=10
EOF
cat > "$UNIT_DIR/commind-sync.timer" <<EOF
[Unit]
Description=COMMIND 시트 동기화 5분마다
[Timer]
OnBootSec=2min
OnUnitActiveSec=5min
[Install]
WantedBy=timers.target
EOF
cat > "$UNIT_DIR/commind-retrain.service" <<EOF
[Unit]
Description=COMMIND AI 모델 업데이트 (실제 데이터가 늘었을 때만 새 버전)
[Service]
Type=oneshot
WorkingDirectory=$HERE
ExecStart=$PY $HERE/update_model.py --trigger 하루한번자동
Nice=15
EOF
cat > "$UNIT_DIR/commind-retrain.timer" <<EOF
[Unit]
Description=COMMIND AI 모델 업데이트 하루 한 번
[Timer]
OnCalendar=*-*-* 03:17
Persistent=true
[Install]
WantedBy=timers.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now commind-sync.timer commind-retrain.timer
systemctl --user list-timers --no-pager | grep -E "NEXT|commind" || true
echo "자동 실행 등록됨"
