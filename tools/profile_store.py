#!/usr/bin/env python3
"""게임별 프로필. 메인 설정 파일 안의 "profiles" 에 게임마다 다른 값만 적어 둔다.
프로그램은 "active_profile" 로 고른 프로필을 공통 값 위에 덮어쓴다.

  ./profile.sh                         목록과 현재 프로필
  ./profile.sh use apex                현재 프로필 바꾸기
  ./profile.sh new valorant [apex]     새로 만들기 (뒤에 적은 프로필을 복사, 생략하면 현재 프로필). 감도는 복사하지 않는다
  ./profile.sh show [apex]             프로필에 적힌 값
  ./profile.sh set conf_threshold 0.3 [apex]
                                       값 바꾸기 (생략하면 현재 프로필)
  ./profile.sh unset conf_threshold [apex]
                                       프로필에서 빼고 공통 값을 쓰기

설정 파일: inference_pc/build/bin/Release/simple_config.json
"""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
CFG = os.environ.get("NEEDAIMBOT_CONFIG", os.path.join(ROOT, "inference_pc/build/bin/Release/simple_config.json"))
AIM_DEF = os.path.join(ROOT, "inference_pc/needaimbot/cuda/aim_params.def")
SENS = ("aim_px_per_count", "aim_hip_px_per_count")
RESERVED = {"show", "scale", "use", "new", "set", "unset", "list", "forget-recoil"}


def load(path):
    try:
        with open(path) as f:
            d = json.load(f)
    except FileNotFoundError:
        sys.exit("파일이 없습니다: %s" % path)
    except ValueError as e:
        sys.exit("JSON 형식이 잘못됐습니다: %s (%s)" % (path, e))
    if not isinstance(d, dict):
        sys.exit("JSON 형식이 잘못됐습니다: %s" % path)
    return d


def store(path, d):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=4, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def aim_defaults():
    """코드에 내장된 조준 값. 설정 파일에는 없어도 프로필에서 덮어쓸 수 있다."""
    with open(AIM_DEF) as f:
        found = re.findall(r'^AIM_PARAM\(\w+,\s*\w+,\s*([-0-9.]+)f,\s*"(\w+)"', f.read(), re.M)
    return {k: float(v) for v, k in found}


def profiles(d):
    p = d.get("profiles", {})
    if not isinstance(p, dict) or not all(isinstance(v, dict) for v in p.values()):
        sys.exit("설정 파일의 profiles 형식이 잘못됐습니다.")
    return p


def pick(d, name=None):
    """쓸 프로필 이름. 생략하면 현재 프로필."""
    name = name or d.get("active_profile", "")
    if name not in profiles(d):
        have = ", ".join(profiles(d)) or "없음"
        sys.exit(("'%s' 프로필이 없습니다." % name if name else "프로필을 먼저 고르세요: ./profile.sh use <이름>") + " 있는 프로필: " + have)
    return name


def check_engine(d, name):
    engine = {**d, **profiles(d)[name]}.get("engine_path", "")
    if not os.path.exists(os.path.join(ROOT, engine)):
        sys.exit("%s 프로필의 모델 파일이 없습니다: %s" % (name, engine))


def main(a):
    cmd = a[0] if a else "list"
    d = load(CFG)
    if cmd == "list" and len(a) <= 1:
        for n, p in profiles(d).items():
            ads, hip = p.get(SENS[0]), p.get(SENS[1])
            sens = "조준 %s / 일반 %s" % (ads or "안 잼", hip or ads or "안 잼") if ads or hip else "아직 안 잼"
            print("%s %-14s 감도 %-24s %s" % ("*" if n == d.get("active_profile") else " ", n, sens,
                                             os.path.basename(p.get("engine_path", "(공통 모델)"))))
        if not profiles(d):
            print("프로필이 없습니다. ./profile.sh new <이름> 으로 만드세요.")
        return
    if cmd == "use" and len(a) == 2:
        d["active_profile"] = pick(d, a[1])
        check_engine(d, a[1])
        store(CFG, d)
        print("현재 프로필: %s" % a[1])
    elif cmd == "new" and len(a) in (2, 3):
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,31}", a[1]) or a[1] in RESERVED:
            sys.exit("이름은 영문, 숫자, -, _ 만 쓸 수 있습니다 (명령 이름은 제외).")
        if a[1] in profiles(d):
            sys.exit("이미 있는 프로필입니다: %s" % a[1])
        src = pick(d, a[2] if len(a) == 3 else None) if profiles(d) else None
        d.setdefault("profiles", {})[a[1]] = {k: v for k, v in (d["profiles"][src] if src else {}).items() if k not in SENS}
        store(CFG, d)
        print("%s 프로필을 만들었습니다%s." % (a[1], " (%s 복사, 감도 제외)" % src if src else ""))
        print("다음: ./profile.sh set engine_path engines/<모델>.engine %s  ->  ./measure_sens.sh %s" % (a[1], a[1]))
    elif cmd == "show" and len(a) <= 2:
        name = pick(d, a[1] if len(a) == 2 else None)
        print(name)
        print(json.dumps(profiles(d)[name], indent=4, ensure_ascii=False))
    # 반동 학습을 없애서 쓰지 않음 (2026-12-27, 이유는 simple_main.cpp). 되살리려면 known에 "aim_recoil_learn": False도 넣을 것
    # elif cmd == "forget-recoil" and len(a) <= 2:
    #     name = pick(d, a[1] if len(a) == 2 else None)
    #     try:
    #         os.remove(os.path.join(os.path.dirname(CFG), "recoil_%s.bin" % name))
    #         print("%s: 저장된 반동을 지웠습니다." % name)
    #     except FileNotFoundError:
    #         print("%s: 저장된 반동이 없습니다." % name)
    elif (cmd == "set" and len(a) in (3, 4)) or (cmd == "unset" and len(a) in (2, 3)):
        n = 3 if cmd == "set" else 2
        name, key = pick(d, a[n] if len(a) > n else None), a[1]
        p = profiles(d)[name]
        if cmd == "unset":
            if p.pop(key, None) is None:
                sys.exit("%s 프로필에 %s 항목이 없습니다." % (name, key))
        else:
            known = {**aim_defaults(), SENS[1]: 0.0, "aim_y_scale": 1.0, "aim_sens_adapt": False, "aim_fast_predict": False, "aim_head_track": False, "shoot_offset_auto": False, "shoot_offset_auto_delay_ms": 250, "conf_start_threshold": 0.0, **{k: v for k, v in d.items() if k not in ("profiles", "active_profile")}}
            if key not in known:
                sys.exit("모르는 항목입니다: %s" % key)
            try:
                val = json.loads(a[2])
            except ValueError:
                val = a[2]
            want = known[key]
            number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
            if not (type(val) is type(want) or (number(val) and number(want))):
                sys.exit("%s 의 값 형식이 맞지 않습니다 (지금 공통 값: %s)" % (key, json.dumps(want)))
            p[key] = val
            if key == "engine_path":
                check_engine(d, name)
        store(CFG, d)
        print("%s: %s = %s" % (name, key, json.dumps(p.get(key, "공통 값"), ensure_ascii=False)))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
