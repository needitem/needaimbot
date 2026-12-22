#!/bin/bash
# 게임별 프로필 관리. 사용법: ./profile.sh help
exec python3 "$(dirname "$(readlink -f "$0")")/tools/profile_store.py" "$@"
