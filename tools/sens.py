#!/usr/bin/env python3
"""인게임 마우스 감도를 재서 게임 프로필에 저장한다. 이동이 화면에 보이기까지의 지연도 알려준다.

맨 앞에 프로필 이름을 적을 수 있다 (예: ./measure_sens.sh apex show). 생략하면 현재 프로필.

  ./measure_sens.sh                   재기. 게임 PC 에서 스트리머를 켜 두고 실행한 뒤,
                                      안내에 따라 엄지버튼과 우클릭을 각각 약 10초 누르고 있는다.
                                      표적은 필요 없고, 본 프로그램은 꺼 둔다.
  ./measure_sens.sh show              현재 값
  ./measure_sens.sh scale 2.0 1.5 [ads|hip]
                                      감도를 2.0 -> 1.5 로 바꿨을 때 비례 계산. 생략하면 둘 다.
                                      마우스 DPI 는 이 값과 관계없다

저장하는 값 (나머지 설정은 건드리지 않는다)
  aim_px_per_count      조준 감도 (우클릭)
  aim_hip_px_per_count  일반 감도 (엄지버튼만). 0 이면 조준 값을 같이 쓴다
"""
import math, os, signal, statistics as st, subprocess, sys, tempfile

import numpy as np

import profile_store as profile

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
BIN = os.path.join(ROOT, "inference_pc/build/bin/Release/simple_inference")
KEYS = {"ads": ("aim_px_per_count", "조준(우클릭)"), "hip": ("aim_hip_px_per_count", "일반(엄지버튼)")}
LO, HI, MIN_PAIRS = 0.05, 20.0, 10
MAX_PAIR_GAP = 2  # 짝지을 두 스텝 사이의 최대 간격 (스텝 수)
# 앱의 StepFrameRecorder::Rec 와 같은 배치 (step_frame_recorder.hpp)
FRAME_DTYPE = np.dtype([("injX", "<i8"), ("adsAge", "<u2"), ("ads", "u1"), ("lag", "u1"),
                        ("ageUs", "<u4"), ("gray", "u1", (160, 160))])
FRAMES_PER_STEP, MAX_SHIFT, TILE, MIN_TEXTURE, MIN_TILES = 10, 24, 32, 1.5, 4
DELAY_STEPS, MIN_DELAY_STEPS = 40, 10  # 지연을 재는 데 쓰는 스텝 수, 최소 수
BANK_MAX = 5                           # 컨트롤러가 고려하는 최대 지연 (pd_controller.cuh kBankD)


def shift_px(a, b):
    """배경이 a -> b 사이에 가로로 밀린 px. 총과 조준점처럼 화면에 고정된 부분은 뺀다. 못 재면 None."""
    H, W = a.shape
    M = MAX_SHIFT
    votes = []
    for y in range(0, H - TILE + 1, TILE // 2):
        for x in range(M, W - M - TILE + 1, TILE // 2):
            p = a[y:y + TILE, x:x + TILE]
            if np.abs(np.diff(p, axis=1)).mean() < MIN_TEXTURE:
                continue
            strip = b[y:y + TILE, x - M:x + TILE + M]
            win = np.lib.stride_tricks.sliding_window_view(strip, TILE, axis=1)   # (행, 이동, 열)
            d = win - p[:, None, :]
            d = d - d.mean(axis=(0, 2), keepdims=True)       # 밝기 변화 무시
            cost = np.abs(d).mean(axis=(0, 2))
            n = int(cost.argmin())
            if n in (0, 2 * M) or cost[n] > 0.6 * np.median(cost):
                continue                                     # 뚜렷하게 맞는 위치가 없음
            l, c, r = cost[n - 1], cost[n], cost[n + 1]
            votes.append(n - M + 0.5 * (l - r) / max(l, r, 1e-9) / max(1e-9, 1 - c / max(l, r, 1e-9)) if max(l, r) > c else n - M)
    votes = np.array(votes)
    moving = votes[np.abs(votes) > 0.6]
    if len(moving) < MIN_TILES or len(moving) < 0.25 * len(votes):
        return 0.0 if len(votes) >= MIN_TILES else None
    near = moving[np.abs(moving - np.median(moving)) < 1.5]
    return float(np.median(near)) if len(near) >= MIN_TILES else None


def moves_from_frames(path):
    """마우스를 움직이기 전후의 화면을 비교해 배경이 밀린 거리로 잰다.

    (감도별 스텝 목록, [(지연 프레임, 지연 ms)]) 를 돌려준다."""
    size = os.path.getsize(path)
    if size % FRAME_DTYPE.itemsize:
        sys.exit("화면 기록 파일이 손상됐습니다: %s" % path)
    rec = np.fromfile(path, FRAME_DTYPE)
    steps, cur = [], {}
    for i in range(len(rec)):
        if rec["lag"][i] == 0:
            cur = {}
            steps.append(cur)
        cur[int(rec["lag"][i])] = i
    img = lambda i: rec["gray"][i].astype(np.float32)
    prev, use = None, []
    for s in steps:
        if 0 not in s:
            continue
        inj = int(rec["injX"][s[0]])
        if prev is not None and inj != prev and len(s) == FRAMES_PER_STEP:
            same = len({int(rec["ads"][i]) for i in s.values()}) == 1
            if same:
                use.append((s, inj - prev))
        prev = inj

    # 밀림이 나타나는 프레임(지연)을 앞쪽 일부 스텝으로 찾는다
    score = [0.0] * FRAMES_PER_STEP
    for s, c in use[:40]:
        for k in range(1, FRAMES_PER_STEP):
            v = shift_px(img(s[k - 1]), img(s[k]))
            score[k] += -(v or 0.0) * (1 if c > 0 else -1)
    lag = max(range(FRAMES_PER_STEP), key=score.__getitem__)
    before, after = max(0, lag - 2), min(FRAMES_PER_STEP - 1, lag + 2)

    found = {"hip": [], "ads": []}
    for n, (s, c) in enumerate(use):
        v = shift_px(img(s[before]), img(s[after]))
        if v is not None:
            found["ads" if rec["ads"][s[0]] else "hip"].append((n, c, -v))

    # 스텝마다 최종 이동의 절반 이상이 처음 보인 프레임 = 지연
    delays = []
    for s, c in use[::max(1, len(use) // DELAY_STEPS)]:
        total = shift_px(img(s[before]), img(s[after]))
        if not total or total * c >= 0:
            continue
        for k in range(before + 1, after + 1):
            v = shift_px(img(s[before]), img(s[k]))
            if v is not None and v / total >= 0.5:
                delays.append((k, int(rec["ageUs"][s[k]]) / 1000))
                break
    return found, delays


def print_delay(delays):
    if len(delays) < MIN_DELAY_STEPS:
        print("화면 반영 지연: 쓸 수 있는 스텝 %d개 (최소 %d) - 알 수 없음" % (len(delays), MIN_DELAY_STEPS))
        return
    frames, ms = (np.array(v) for v in zip(*delays))
    hi = int(np.sort(frames)[int(0.9 * len(frames))])
    print("화면 반영 지연: %.1f ms, %d프레임 (느린 10%%는 %d프레임 이상, 스텝 %d개)"
          % (np.median(ms), np.median(frames), hi, len(delays)))
    if hi > BANK_MAX:
        print("  주의: 컨트롤러가 고려하는 최대 %d프레임을 넘습니다. 조준이 흔들릴 수 있습니다." % BANK_MAX)


def fit(path):
    """{"hip": (중앙값, 사분위 폭, 좌우 쌍 수), "ads": ...}. 믿을 수 없는 쪽은 이유를 출력하고 뺀다."""
    found, delays = moves_from_frames(path)
    print_delay(delays)
    res = {}
    for k, s in found.items():
        name = KEYS[k][1]
        # 반대 방향으로 이어진 두 스텝을 묶는다. 표적이 스스로 움직인 거리는 두 스텝에
        # 같은 방향으로 들어가므로, 빼면 일정한 속도의 움직임이 상쇄된다.
        v, n = [], 0
        while n + 1 < len(s):
            (i0, c0, m0), (i1, c1, m1) = s[n], s[n + 1]
            if c0 * c1 < 0 and i1 - i0 <= MAX_PAIR_GAP:
                v.append((m0 - m1) / (c0 - c1))
                n += 2
            else:
                n += 1
        if len(v) < MIN_PAIRS:
            print("%s: 쓸 수 있는 좌우 쌍 %d개 (최소 %d) - 건너뜀" % (name, len(v), MIN_PAIRS))
            continue
        q = st.quantiles(v, n=4)
        g, spread = st.median(v), q[2] - q[0]
        if not LO <= g <= HI or spread > 0.2 * g:
            print("%s: 결과가 불안정함 (중앙값 %.3f, 사분위 폭 %.3f) - 건너뜀. 그동안 마우스나 캐릭터를 움직이지 않았는지 확인" % (name, g, spread))
            continue
        print("%s: %.3f (사분위 폭 %.3f, 좌우 쌍 %d개)" % (name, g, spread, len(v)))
        res[k] = (g, spread, len(v))
    if not res:
        sys.exit("쓸 수 있는 결과가 없습니다. 무늬가 뚜렷한 곳을 보고 다시 재세요.")
    return res


def current(d, k):
    other = "ads" if k == "hip" else "hip"
    return d.get(KEYS[k][0]) or d.get(KEYS[other][0]) or 1.0


def write_gain(d, k, g):
    key, name = KEYS[k]
    if not (math.isfinite(g) and LO <= g <= HI):
        sys.exit("%s=%s 는 허용 범위 %s~%s 밖입니다." % (key, g, LO, HI))
    print("%s %s: %.4g -> %.4g" % (name, key, current(d, k), g))
    d[key] = float("%.4g" % g)


def app_running():
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                if os.path.basename(os.readlink("/proc/%s/exe" % p)).startswith("simple_inference"):
                    return True
            except OSError:
                pass
    return False


def measure(cfg):
    if not os.path.exists(BIN):
        sys.exit("앱이 빌드되어 있지 않습니다. inference_pc/build.sh 를 먼저 실행하세요.")
    if app_running():
        sys.exit("본 프로그램이 켜져 있습니다. 화면과 마우스를 같이 쓸 수 없으니 끄고 다시 실행하세요.")
    with tempfile.TemporaryDirectory(prefix="sens-") as tmp:
        out = os.path.join(tmp, "steps.bin")
        p = subprocess.Popen([BIN, cfg, "--measure-sens", out])
        # Ctrl+C 는 측정 프로그램이 받아 그때까지의 기록을 저장한다
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        code = p.wait()
        signal.signal(signal.SIGINT, signal.default_int_handler)
        if code != 0:
            sys.exit("측정하지 못했습니다. 설정은 바꾸지 않았습니다.")
        print("분석 중...")
        return fit(out)


def main(a):
    cfg = profile.load(profile.CFG)
    name = a.pop(0) if a and a[0] in profile.profiles(cfg) else None
    if (a[:1], len(a)) not in (([], 0), (["show"], 1), (["scale"], 3), (["scale"], 4)):
        sys.exit(__doc__)
    if len(a) == 4 and a[3] not in KEYS:
        sys.exit("마지막 인자는 ads 또는 hip 이어야 합니다.")
    name = profile.pick(cfg, name)
    print("프로필: %s" % name)
    if not a:
        new = {k: v[0] for k, v in measure(profile.CFG).items()}
        cfg = profile.load(profile.CFG)  # 재는 동안 파일이 바뀌었을 수 있다
        d = profile.profiles(cfg)[profile.pick(cfg, name)]
    else:
        d = profile.profiles(cfg)[name]
        if not (d.get(KEYS["ads"][0]) or d.get(KEYS["hip"][0])):
            sys.exit("아직 감도를 재지 않은 프로필입니다. ./measure_sens.sh %s 로 재세요." % name)
        if a[0] == "show":
            print("조준(우클릭) %.4g / 일반(엄지버튼) %.4g" % (current(d, "ads"), current(d, "hip")))
            return
        try:
            old, now = float(a[1]), float(a[2])
        except ValueError:
            sys.exit("감도는 숫자로 입력하세요.")
        if not (old > 0 and now > 0 and math.isfinite(old) and math.isfinite(now)):
            sys.exit("감도는 0보다 커야 합니다.")
        new = {k: current(d, k) * now / old for k in ([a[3]] if len(a) == 4 else KEYS)}
    # 일반 값이 0(조준 값을 따라감)일 때 조준만 바뀌면 일반까지 바뀌므로 지금 값을 적어 둔다
    if d.get(KEYS["ads"][0]):
        new.setdefault("hip", current(d, "hip"))
    for k, g in new.items():
        write_gain(d, k, g)
    profile.store(profile.CFG, cfg)
    print("저장했습니다: %s 프로필 (%s)" % (name, profile.CFG))


if __name__ == "__main__":
    main(sys.argv[1:])
