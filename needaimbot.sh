#!/bin/bash
# ── 실행 / 종료 ──────────────────────────────────────────────────
#   실행        : ./needaimbot.sh            # 마지막에 쓴 프로필로 포그라운드 실행
#   게임 지정   : ./needaimbot.sh apex       # 프로필 목록은 ./profile.sh
#   화면        : 숫자 키로 총 바꾸기, a 조준, r 녹화 켜고 끄기, l 로그 보기, q 끄기. 로그는 inference_pc/logs (최근 10개)
#   종료        : Ctrl-C                      # 클럭 자동 복원됨
#   백그라운드  : nohup ./needaimbot.sh >/tmp/needaimbot.log 2>&1 &
#                 종료 시  →  pkill -INT -f build/bin/Release/simple_inference
# ────────────────────────────────────────────────────────────────
cd "$(dirname "$(readlink -f "$0")")/inference_pc"  # 스크립트 위치 기준 — 폴더 이동에 안전

# 게임 이름을 주면 설정의 현재 프로필로 고른다. 프로필은 프로그램이 simple_config.json 에서 직접 읽는다.
if [ $# -ge 1 ] && [[ "$1" != -* && "$1" != *.json ]]; then
    python3 ../tools/profile_store.py use "$1" || exit 1
    shift
fi

# 터미널에서 직접 켜면 메뉴 화면을 띄우고 로그는 파일로 보낸다. nohup 등에서는 로그를 그대로 출력한다.
PANEL=""
if [ -t 0 ] && [ -t 1 ] && [[ " $* " != *" --help "* && "$*" != *.json* ]]; then
    PANEL=1
fi

# 세션 동안만 GPU/CPU 클럭을 최대로 고정 (지터 제거 + 추론 1.35ms 실현).
# 종료(정상/Ctrl-C) 시 원래 DVFS 상태로 되돌린다.
CLOCK_STORE="/tmp/l4t_dfs_needaimbot.conf"

INFER_PID=""
restore_clocks() {
    # 자식(추론 바이너리)이 살아있으면 먼저 정리 후 클럭 복원.
    if [ -n "$INFER_PID" ] && kill -0 "$INFER_PID" 2>/dev/null; then
        kill -INT "$INFER_PID" 2>/dev/null
        wait "$INFER_PID" 2>/dev/null
    fi
    if [ -f "$CLOCK_STORE" ]; then
        sudo jetson_clocks --restore "$CLOCK_STORE" \
            && echo "[needaimbot] jetson_clocks 복원됨 (DVFS 재활성화)"
    fi
}
# EXIT: 정상 종료. INT/TERM/HUP: Ctrl-C, kill, 터미널 종료 등 어떤 종료에도 복원.
trap restore_clocks EXIT
trap 'exit 130' INT TERM HUP

echo "[needaimbot] jetson_clocks 고정 중..."
# 고정 전 상태를 복원용으로 저장. 이미 파일이 있으면 그게 '고정 전' 상태이므로
# 덮어쓰지 않는다(덮어쓰면 이전 세션이 비정상 종료된 경우 '고정된' 상태가 저장돼
# 복원이 무의미해짐 + 대화형 y/n 프롬프트로 무인 실행이 멈춤).
if [ ! -f "$CLOCK_STORE" ]; then
    sudo jetson_clocks --store "$CLOCK_STORE"
fi
sudo jetson_clocks                          # 최대 클럭으로 고정
echo "[needaimbot] jetson_clocks 고정 완료"

# 백그라운드 실행 + wait: 시그널이 스크립트에 전달되어 trap이 돌게 한다.
# (포그라운드 exec이면 종료 후 복원 코드가 실행되지 않음)
if [ -z "$PANEL" ]; then
    ./build/bin/Release/simple_inference "$@" &
    INFER_PID=$!
    wait "$INFER_PID"
    exit $?
fi

mkdir -p logs
ls -1t logs/needaimbot_*.log 2>/dev/null | tail -n +10 | xargs -r -d '\n' rm -f --
LOG="$PWD/logs/needaimbot_$(date +%Y%m%d_%H%M%S).log"
PROFILE=$(python3 -c 'import json; print(json.load(open("build/bin/Release/simple_config.json")).get("active_profile") or "default")')
./build/bin/Release/simple_inference --control "${LOG%.log}.control" "$@" > "$LOG" 2>&1 < /dev/null &
INFER_PID=$!
python3 -s -B -W ignore ../tools/panel.py "$INFER_PID" "$LOG" "$PROFILE" "$@"
case $? in
    0) exit 0 ;;                                # 사용자가 끔: trap이 프로그램을 끄고 클럭을 되돌린다
    3) wait "$INFER_PID"; exit $? ;;            # 프로그램이 스스로 끝남
    *) echo "[needaimbot] 메뉴 화면이 멈췄지만 프로그램은 계속 돕니다. 끄기: Ctrl-C, 로그: $LOG"
       wait "$INFER_PID" ;;
esac
