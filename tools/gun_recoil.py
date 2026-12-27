"""총별 반동. 적이 안 보일 때 쏘면, 재 둔 만큼 화면을 내린다.

  ./gun.sh list                      잰 총과 지금 쓰는 총
  ./gun.sh use "폭파 AKM"            총 고르기. 대소문자는 상관없음 (실행 중에도 바로 바뀜)
  ./gun.sh off                       반동 내리기 끄기
  ./gun.sh measure "폭파 AKM" [녹화폴더]
                                     녹화에서 반동을 재서 저장하고 고르기 (기본: 마지막 녹화)
  ./gun.sh tune "폭파 AKM" [녹화폴더]
                                     반동을 내리며 쏜 녹화에서 남은 만큼을 재서 값을 고치기
  ./gun.sh remove "폭파 AKM"

재는 방법: ./gun.sh off 를 하고 ./needaimbot.sh 게임 --no-aim --record-aim 으로 켠다.
사람이 없는 벽을 조준하고, 마우스를 움직이지 않고 탄창 끝까지 5번 쏜다. 매번 조준을 풀고
2초 쉰다. 배율이나 부착물이 바뀌면 다시 잰다.

맞추는 방법: ./needaimbot.sh 게임 --no-aim --record-aim 으로 켜고 똑같이 쏜 뒤 tune.

다른 게임 프로필: 앞에 --profile 이름. 저장: guns/<프로필>.json
"""
import csv, glob, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
CFG = os.path.join(ROOT, "inference_pc/build/bin/Release/simple_config.json")
STEP = 0.025


def config():
    with open(CFG) as f:
        return json.load(f)


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {"active": "", "guns": {}}


def save(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = json.dumps(d, indent=2, ensure_ascii=False)
    text = re.sub(r"\[[^\[\]{}]*\]", lambda m: re.sub(r"\s+", " ", m[0]), text)   # one line per curve
    with open(path + ".tmp", "w") as f:
        f.write(text + "\n")
    os.replace(path + ".tmp", path)


# ---- measuring: how far the scene moved, from the wall alone -------------------

def prep(path):
    import cv2, numpy as np
    im = cv2.imread(path)
    if im is None:
        sys.exit("그림을 읽을 수 없습니다: %s" % path)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    b, gr, r = (im[..., i].astype(int) for i in range(3))
    bad = (im.max(2) > 125) | (r - b > 28) | (b - gr > 22)          # flash, red sight, laser
    thin = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8)) > 14
    grow = lambda x: np.convolve(x, np.ones(5), "same") > 0
    lines = np.zeros_like(thin)                                     # cross hairs move with the gun
    lines[:, grow(thin.mean(0) > .35)] = True
    lines[grow(thin.mean(1) > .35)] = True
    lines |= cv2.morphologyEx(thin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 25), np.uint8)) > 0   # tilted ones too
    bad = cv2.dilate((bad | lines).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    bad[int(.75 * h):, int(.375 * w):int(.78 * w)] = True           # the gun
    m = (~bad).astype(np.float32)
    f = lambda s: cv2.GaussianBlur(g * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
    return (f(1.2) - f(9)) * m, m


def match(a, wa, b, wb, near, reach):
    """Shift of b against a: masked correlation over all shifts. (dx, dy, score, lead over the next peak)"""
    import numpy as np
    h, w = a.shape
    s = (2 * h, 2 * w)
    F = lambda x: np.fft.rfft2(x, s)
    back = lambda x: np.fft.irfft2(x, s)
    fwa, fwb = F(wa), F(wb)
    den = np.sqrt(np.maximum(back(fwb * np.conj(F(a * a))), 1e-3) * np.maximum(back(F(b * b) * np.conj(fwa)), 1e-3))
    c = np.where(back(fwb * np.conj(fwa)) > .2 * h * w, back(F(b) * np.conj(F(a))) / den, -1)
    c = np.fft.fftshift(c)
    y0, x0 = h + int(round(near[1])) - reach, w + int(round(near[0])) - reach
    if y0 < 0 or x0 < 0 or y0 + 2 * reach + 1 > 2 * h or x0 + 2 * reach + 1 > 2 * w:
        return 0, 0, 0, 0
    p = c[y0:y0 + 2 * reach + 1, x0:x0 + 2 * reach + 1]
    j, i = np.unravel_index(p.argmax(), p.shape)
    v = p[j, i]
    q = p.copy()
    q[max(0, j - 4):j + 5, max(0, i - 4):i + 5] = -1
    dx, dy = float(x0 + i - w), float(y0 + j - h)
    if 0 < j < 2 * reach and 0 < i < 2 * reach:
        peak = lambda m, n: .5 * (m - n) / (m - 2 * v + n - 1e-9)
        dy += peak(p[j - 1, i], p[j + 1, i])
        dx += peak(p[j, i - 1], p[j, i + 1])
    return dx, dy, v, v - q.max()


def follow(paths):
    """Path of the scene over one spray. Each frame is matched to several earlier ones, so errors do not add up."""
    import cv2, numpy as np
    cv2.setNumThreads(1)
    p = [prep(x) for x in paths]
    pos, sure = np.zeros((len(p), 2)), np.zeros(len(p))
    for k in range(1, len(p)):
        e = []
        for lag in (1, 2, 3, 5, 8, 12):
            if k < lag or (lag > 1 and abs(pos[k - 1] - pos[k - lag]).max() > 95):
                continue
            m = match(*p[k - lag], *p[k], pos[k - 1] - pos[k - lag] if lag > 1 else (0, 0), 34 if lag == 1 else 26)
            if m[2] > .35 and m[3] > .05:
                e.append((pos[k - lag, 0] + m[0], pos[k - lag, 1] + m[1], m[2] * min(m[3], .3)))
        pos[k] = pos[k - 1]
        if e:
            e = np.array(e)
            close = np.hypot(e[:, None, 0] - e[None, :, 0], e[:, None, 1] - e[None, :, 1]) < 3
            use = close[(close * e[:, 2]).sum(1).argmax()]
            pos[k], sure[k] = np.average(e[use, :2], axis=0, weights=e[use, 2]), use.sum()
    return pos, sure


def overlap(paths, pos):
    """Do the marks on the wall line up when frames are moved by the measured path? About 0 if the path is wrong."""
    import cv2, numpy as np
    g = [cv2.cvtColor(cv2.imread(x), cv2.COLOR_BGR2GRAY).astype(np.float32) for x in paths]
    g = [x - cv2.GaussianBlur(x, (0, 0), 8) for x in g]
    h, w = g[0].shape
    corners = [(.05, .05, .39, .39), (.05, .6, .39, .94), (.57, .05, .94, .34)]      # clear of the cross hairs and the gun
    out = []
    for k in range(8, len(g), 3):
        d = pos[k] - pos[k - 8]
        m = cv2.warpAffine(g[k], np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]), (w, h), borderValue=float("nan"))
        for y0, x0, y1, x1 in corners:
            s = np.s_[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
            a, b = m[s], g[k - 8][s]
            ok = np.isfinite(a) & (abs(a) < 25) & (abs(b) < 25)
            if ok.sum() > .3 * ok.size:
                out.append(np.corrcoef(a[ok], b[ok])[0, 1])
    return float(np.nanmean(out)) if len(out) > 20 else 0.0


def track(paths):
    pos, sure = follow(paths)
    return pos, sure, overlap(paths, pos)


def tracks_of(folder, need=1.0):
    """Every aimed spray: (time, scene path in px, counts sent before each frame)"""
    import numpy as np
    from multiprocessing import Pool
    with open(os.path.join(folder, "meta.csv")) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) for r in rows])
    t, b, sent = col("capture_us") / 1e6, col("buttons").astype(int), np.c_[col("dx"), col("dy")]
    fire = (b & 3) == 3
    edge = np.r_[True, np.diff(t) > .1]
    sprays = []
    for i in np.where(fire & (edge | ~np.r_[False, fire[:-1]]))[0]:
        j = i
        while j + 1 < len(t) and fire[j + 1] and not edge[j + 1]:
            j += 1
        if t[j] - t[i] >= need:
            sprays.append((i, j))
    if len(sprays) < 3:
        sys.exit("조준하고 %.1f초 넘게 쏜 연사가 %d번뿐입니다. 3번 이상(권장 5번) 필요합니다." % (need, len(sprays)))
    with Pool(min(5, len(sprays))) as pool:
        found = pool.map(track, [[os.path.join(folder, "images", r["filename"]) for r in rows[i:j + 1]] for i, j in sprays], chunksize=1)
    out = []
    for n, ((i, j), (pos, sure, fit)) in enumerate(zip(sprays, found), 1):
        good = (sure[1:] > 1).mean() > .8 and fit > .3
        print("  %d번째 연사: %.1f초, 벽 자국 일치 %.2f, 끝에서 %+dpx%s" % (n, t[j] - t[i], fit, pos[-1, 1], "" if good else "  (뺌: 제대로 재지 못함)"))
        if good:
            out.append((t[i:j + 1] - t[i], pos, np.r_[np.zeros((1, 2)), np.cumsum(sent[i:j], 0)]))
    if len(out) < 3:
        sys.exit("제대로 잰 연사가 3번보다 적습니다. 무늬가 있는 벽에 다시 쏴 주세요.")
    return out


def measure(folder, px):
    import numpy as np
    tracks = [(x, p + px * s) for x, p, s in tracks_of(folder)]        # add back what the program cancelled
    # The view falls back once the magazine is empty: stop at the top.
    end = min(x[p[:, 1].argmax()] for x, p in tracks)
    grid = np.arange(0, end + 1e-9, STEP)
    return grid, np.array([[np.interp(grid, x, p[:, k]) for k in (1, 0)] for x, p in tracks])


def tune(folder, gun, px):
    """Add to the curve what is still left on screen. (up, side, left before, spread)"""
    import numpy as np
    step = gun["step_ms"] / 1000
    grid = np.arange(len(gun["up"])) * step
    tracks = tracks_of(folder, .6 * grid[-1])
    for x, _, s in tracks:
        want = np.interp(x[-1], grid, gun["up"]) / px
        if abs(s[-1, 1] - want) > .15 * abs(want) + 10:
            sys.exit("녹화 때 내린 양이 이 총의 값과 다릅니다(%d, 예상 %d). 이 총을 골라 --no-aim 으로 녹화했는지 확인해 주세요." % (s[-1, 1], want))
    end = min(x[-1] for x, _, _ in tracks)
    left = np.array([[np.interp(np.minimum(grid, end), x, p[:, k]) for k in (1, 0)] for x, p, _ in tracks])
    w = np.ones(5) / 5
    smooth = lambda v: np.convolve(np.pad(v, 2, mode="edge"), w, "valid")
    add = np.array([smooth(v) for v in left.mean(0)])
    add[:, 0] = 0
    return np.array(gun["up"]) + add[0], np.array(gun["side"]) + add[1], left


def main():
    a = sys.argv[1:]
    cfg = config()
    name = cfg.get("active_profile") or "default"
    if a[:1] == ["--profile"] and len(a) > 1:
        name, a = a[1], a[2:]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or (name != "default" and name not in cfg.get("profiles", {})):
        sys.exit("없는 프로필입니다: %s" % name)
    path = os.path.join(ROOT, "guns", name + ".json")
    d = load(path)
    cmd = a[0] if a else "help"
    if len(a) > 1:                       # an existing name in any case
        a[1] = next((g for g in d["guns"] if g.lower() == a[1].lower()), a[1])
    if cmd == "list" and len(a) == 1:
        print("프로필 %s" % name)
        for g, v in d["guns"].items():
            print("  %s %-12s %.1f초 동안 위로 %dpx (연사 %d번, 편차 %dpx)" % ("*" if g == d["active"] else " ", g, (len(v["up"]) - 1) * v["step_ms"] / 1000, v["up"][-1], v["sprays"], v["spread_px"]))
        print("지금: %s" % (d["active"] or "끔"))
    elif cmd == "use" and len(a) == 2:
        if a[1] not in d["guns"]:
            sys.exit("재지 않은 총입니다: %s (잰 총: %s)" % (a[1], ", ".join(d["guns"]) or "없음"))
        d["active"] = a[1]
        save(path, d)
        print("%s: %s" % (name, a[1]))
    elif cmd == "off" and len(a) == 1:
        d["active"] = ""
        save(path, d)
        print("%s: 끔" % name)
    elif cmd == "remove" and len(a) == 2 and a[1] in d["guns"]:
        del d["guns"][a[1]]
        if d["active"] == a[1]:
            d["active"] = ""
        save(path, d)
        print("%s: %s 지움" % (name, a[1]))
    elif cmd == "measure" and len(a) in (2, 3):
        if not re.fullmatch(r"\w([\w -]{0,28}\w)?", a[1]):
            sys.exit("총 이름은 글자, 숫자, 띄어쓰기, -, _ 만 쓸 수 있습니다.")
        px = cfg.get("profiles", {}).get(name, {}).get("aim_px_per_count")
        if not px:
            sys.exit("먼저 감도를 재 주세요: ./measure_sens.sh %s" % name)
        runs = sorted(glob.glob(os.path.join(ROOT, "inference_pc/datasets/record", name, "*", "meta.csv")))
        if len(a) == 2 and not runs:
            sys.exit("녹화가 없습니다. --no-aim --record-aim 으로 녹화해 주세요.")
        folder = a[2] if len(a) == 3 else os.path.dirname(runs[-1])
        print("%s 를 재는 중 (약 1분)" % folder)
        grid, m = measure(folder, px)
        up, side = m.mean(0)
        spread = float(m[:, 0].std(0, ddof=1).max())
        print("위로 %dpx, 옆으로 %+dpx, 연사마다 편차 최대 %dpx" % (up[-1], side[-1], spread))
        if spread > .25 * max(abs(up).max(), 40):
            sys.exit("연사마다 너무 달라 저장하지 않았습니다. 마우스를 움직이지 않고 다시 쏴 주세요.")
        d["guns"][a[1]] = {"step_ms": round(STEP * 1000), "sprays": len(m), "spread_px": round(spread),
                           "up": [round(float(x), 1) for x in up], "side": [round(float(x), 1) for x in side]}
        d["active"] = a[1]
        save(path, d)
        print("%s 로 저장하고 골랐습니다." % a[1])
    elif cmd == "tune" and len(a) in (2, 3) and a[1] in d["guns"]:
        px = cfg.get("profiles", {}).get(name, {}).get("aim_px_per_count")
        runs = sorted(glob.glob(os.path.join(ROOT, "inference_pc/datasets/record", name, "*", "meta.csv")))
        if len(a) == 2 and not runs:
            sys.exit("녹화가 없습니다. --no-aim --record-aim 으로 녹화해 주세요.")
        folder = a[2] if len(a) == 3 else os.path.dirname(runs[-1])
        print("%s 를 재는 중 (약 1분)" % folder)
        g = d["guns"][a[1]]
        up, side, left = tune(folder, g, px)
        m = left.mean(0)
        print("남은 양 평균: 세로 최대 %dpx, 가로 최대 %dpx (연사마다 편차 %d / %dpx)" % (
            max(m[0], key=abs), max(m[1], key=abs), left[:, 0].std(0, ddof=1).max(), left[:, 1].std(0, ddof=1).max()))
        g["up"], g["side"] = ([round(float(x), 1) for x in v] for v in (up, side))
        save(path, d)
        print("%s 값을 고쳤습니다. 이제 끝에서 %dpx 내립니다." % (a[1], up[-1]))
    else:
        print(__doc__)
        sys.exit(0 if cmd in ("help", "-h", "--help") else 1)


if __name__ == "__main__":
    main()
