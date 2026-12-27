#!/bin/bash
# 총별 반동 재기, 고르기. 사용법: ./gun.sh help
# -s: 사용자 폴더의 numpy는 시스템 OpenCV와 맞지 않는다
exec python3 -s -B -W ignore "$(dirname "$(readlink -f "$0")")/tools/gun_recoil.py" "$@"
