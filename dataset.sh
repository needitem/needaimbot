#!/bin/bash
# 녹화한 화면을 학습 데이터로 만든다. 자세한 설명: ./dataset.sh help
exec python3 "$(dirname "$(readlink -f "$0")")/tools/dataset.py" "$@"
