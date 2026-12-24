#!/bin/bash
# ── 인게임 마우스 감도 + 화면 반영 지연 측정 ──────────────────────────────────────
#   실행  : ./measure_sens.sh                  # 현재 프로필. 엄지버튼(일반) / 우클릭(조준) 각각 약 10초
#   게임  : ./measure_sens.sh apex             # 다른 프로필은 이름을 앞에 (show, scale 도 같음)
#   확인  : ./measure_sens.sh show
#   계산  : ./measure_sens.sh scale 2.0 1.5    # 감도를 2.0 -> 1.5 로 바꿨을 때
#
#   게임 PC 스트리머는 켜 두고, needaimbot.sh 는 꺼 둔 상태에서 실행한다.
# ────────────────────────────────────────────────────────────────
ROOT="$(dirname "$(readlink -f "$0")")"  # 스크립트 위치 기준 — 어디서 실행해도 된다

if ! command -v python3 >/dev/null; then
    echo "[measure_sens] python3 이 필요합니다." >&2
    exit 1
fi
if ! python3 -c "import numpy" 2>/dev/null; then
    echo "[measure_sens] numpy 가 필요합니다: python3 -m pip install numpy" >&2
    exit 1
fi
exec python3 "$ROOT/tools/sens.py" "$@"
