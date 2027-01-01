"""총별 반동. 적이 안 보일 때 쏘면, 재 둔 만큼 화면을 내린다.

  ./gun.sh                           번호로 총 고르기 (실행 중에도 바로 바뀜)
  ./gun.sh list                      잰 총과 지금 쓰는 총
  ./gun.sh use "폭파 AKM"            총 고르기. 대소문자는 상관없음 (실행 중에도 바로 바뀜)
  ./gun.sh use 없음                  반동 내리기 끄기 (./gun.sh off 와 같음)
  ./gun.sh parts                     파츠 종류와 반동 배율
  ./gun.sh parts "AKM" 보정기 수직손잡이
                                     끼운 파츠 바꾸기. 다 빼려면 없음 (실행 중에도 바로 바뀜)
  ./gun.sh measure "폭파 AKM" [녹화폴더] [--parts 보정기 수직손잡이]
                                     녹화에서 반동을 재서 저장하고 고르기 (기본: 마지막 녹화)
                                     --parts: 잴 때 끼고 있던 파츠. 없으면 파츠 없이 잰 것으로 봄
  ./gun.sh tune "폭파 AKM" [녹화폴더]
                                     반동을 내리며 쏜 녹화에서 남은 만큼을 재서 값을 고치기
  ./gun.sh sight "폭파 AKM" 녹화폴더 [녹화폴더...]
                                     쏘는 동안 조준점이 화면 중심에서 벗어나는 위치만 다시 재기
                                     (measure 가 함께 재므로 보통은 필요 없음)
  ./gun.sh remove "폭파 AKM"

재는 방법: ./gun.sh off 를 하고 ./needaimbot.sh 게임 --no-aim --record-aim 으로 켠다.
사람이 없는 벽을 조준하고, 마우스를 움직이지 않고 탄창 끝까지 5번 쏜다. 매번 조준을 풀고
2초 쉰다. 배율이 바뀌면 다시 잰다. 파츠 배율이 있는 게임은 파츠 없이 한 번만 재면 되고,
없는 게임은 부착물이 바뀌어도 다시 잰다.

맞추는 방법: ./needaimbot.sh 게임 --no-aim --record-aim 으로 켜고 똑같이 쏜 뒤 tune.

다른 게임 프로필: 앞에 --profile 이름. 저장: guns/<프로필>.json
"""
import csv, glob, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
CFG = os.path.join(ROOT, "inference_pc/build/bin/Release/simple_config.json")
STEP = 0.025
NONE = "없음"        # chosen like a gun: no recoil control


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


# ---- attachments ---------------------------------------------------------------
# "parts" of the file: {name: {"slot": ..., "recoil": what is left of the recoil}}. They multiply.
# "first_px": some leave more of the recoil at first: this much more, reached after a second.
# "estimated": worked out from the published number, not measured.
# A gun keeps its recoil without any ("bare_up", "bare_side") and what is on it ("parts").
# "up" and "side" are worked out from those, and are all that the program reads.

def label(d, part):
    return part + (" (추정)" if d["parts"].get(part, {}).get("estimated") else "")


def left_with(d, parts):
    r = 1.0
    for p in parts:
        r *= d["parts"][p]["recoil"]
    return r


def first_px(d, gun, parts, n):
    c = sum(d["parts"][p].get("first_px", 0) for p in parts)
    return [c * min(i * gun["step_ms"] / 1000, 1) for i in range(n)]


def put_curve(d, gun, up, side, parts):
    """Store a curve that was measured with these parts on."""
    r = left_with(d, parts)
    first = first_px(d, gun, parts, len(up))
    gun["up"], gun["side"] = ([round(float(x), 1) for x in v] for v in (up, side))
    if d.get("parts"):
        gun["parts"] = list(parts)
        gun["bare_up"], gun["bare_side"] = ([round(float(x - c) / r, 2) for x, c in zip(v, f)]
                                             for v, f in ((up, first), (side, [0] * len(side))))


def put_parts(d, gun, parts):
    r = left_with(d, parts)
    gun["parts"] = list(parts)
    gun["up"] = [round(x * r + c, 1) for x, c in zip(gun["bare_up"], first_px(d, gun, parts, len(gun["bare_up"])))]
    gun["side"] = [round(x * r, 1) for x in gun["bare_side"]]


def slots(d):
    """{slot: [part, ...]} in the order of the file"""
    out = {}
    for p, v in d.get("parts", {}).items():
        out.setdefault(v["slot"], []).append(p)
    return out


def next_part(d, gun, slot):
    """The parts after changing one slot to its next choice; nothing comes after the last."""
    choice = [None] + slots(d)[slot]
    now = next((p for p in gun["parts"] if p in choice), None)
    new = choice[(choice.index(now) + 1) % len(choice)]
    on = {d["parts"][p]["slot"]: p for p in gun["parts"]}
    on[slot] = new
    return [on[s] for s in slots(d) if on.get(s)]


def check_parts(d, names):
    if list(names) == [NONE]:
        return []
    if not d.get("parts"):
        sys.exit("이 게임은 파츠 배율이 없습니다. 파츠가 다르면 다른 총으로 재 주세요.")
    for p in names:
        if p not in d["parts"]:
            sys.exit("모르는 파츠입니다: %s (있는 파츠: %s)" % (p, ", ".join(d["parts"])))
    by = [d["parts"][p]["slot"] for p in names]
    if len(set(by)) < len(by):
        sys.exit("같은 자리에는 하나만 낄 수 있습니다: %s" % ", ".join(names))
    return sorted(names, key=lambda p: list(slots(d)).index(d["parts"][p]["slot"]))


# ---- measuring: how far the scene moved, from the wall alone -------------------

def still_part(paths):
    """Sum of the frames' detail. The gun and its sight stay put on screen and add up; the wall moves and averages out."""
    import cv2, numpy as np
    cv2.setNumThreads(1)
    s = 0
    for p in paths:
        g = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY).astype(np.float32)
        s = s + np.clip(g - cv2.GaussianBlur(g, (0, 0), 6), -20, 20)
    return s, len(paths)


def still_mask(parts):
    """True where the picture moves with the gun. Matching those parts would say that the view never moved."""
    import cv2, numpy as np
    m = abs(cv2.GaussianBlur(sum(s for s, _ in parts) / sum(n for _, n in parts), (0, 0), 1))
    return cv2.dilate((m > 1.6).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def prep(path, still):
    import cv2, numpy as np
    im = cv2.imread(path)
    if im is None:
        sys.exit("그림을 읽을 수 없습니다: %s" % path)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    b, gr, r = (im[..., i].astype(int) for i in range(3))
    if np.median(im.max(2)) > 90:                                   # a bright or yellow wall is not a flash
        bad = (im.max(2) > 238) | (r - gr > 60) | (b - gr > 22)
    else:
        bad = (im.max(2) > 125) | (r - b > 28) | (b - gr > 22)      # flash, red sight, laser
    thin = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8)) > 14
    grow = lambda x: np.convolve(x, np.ones(5), "same") > 0
    lines = np.zeros_like(thin)                                     # cross hairs move with the gun
    lines[:, grow(thin.mean(0) > .35)] = True
    lines[grow(thin.mean(1) > .35)] = True
    lines |= cv2.morphologyEx(thin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 25), np.uint8)) > 0   # tilted ones too
    bad = cv2.dilate((bad | lines).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    bad[int(.75 * h):, int(.375 * w):int(.78 * w)] = True           # the gun
    bad |= still
    m = (~bad).astype(np.float32)
    f = lambda s: cv2.GaussianBlur(g * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
    return (f(1.2) - f(9)) * m, m


GLASS = (.16, .125, .74, .875)       # y0, x0, y1, x1: inside the frame of a red dot sight


def prep_glass(path):
    """For sights whose thick frame fills the edges of the picture: only the wall seen through the glass."""
    import cv2, numpy as np
    im = cv2.imread(path)
    if im is None:
        sys.exit("그림을 읽을 수 없습니다: %s" % path)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b, r = im[..., 0].astype(int), im[..., 2].astype(int)
    bad = (im.max(2) > 125) | (b - r > 25) | (r - b > 45) | (g < 14)      # sparks, sky, the dot, the frame
    m = (cv2.dilate(bad.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0).astype(np.float32)
    f = lambda s: cv2.GaussianBlur(g * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
    h, w = g.shape
    s = np.s_[int(GLASS[0] * h):int(GLASS[2] * h), int(GLASS[1] * w):int(GLASS[3] * w)]
    return ((f(1.2) - f(9)) * m)[s], m[s]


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


def follow(paths, still, ready=None):
    """Path of the scene over one spray. Each frame is matched to several earlier ones, so errors do not add up."""
    import cv2, numpy as np
    cv2.setNumThreads(1)
    ready = ready or (prep_glass if still is None else lambda x: prep(x, still))
    p = [ready(x) for x in paths]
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


def overlap(paths, pos, still):
    """Do the marks on the wall line up when frames are moved by the measured path? About 0 if the path is wrong."""
    import cv2, numpy as np
    g = [cv2.cvtColor(cv2.imread(x), cv2.COLOR_BGR2GRAY).astype(np.float32) for x in paths]
    g = [x - cv2.GaussianBlur(x, (0, 0), 8) for x in g]
    h, w = g[0].shape
    corners = [(.05, .05, .39, .39), (.05, .6, .39, .94), (.57, .05, .94, .34)]      # clear of the cross hairs and the gun
    if still is None:
        corners = [(.18, .16, .46, .42), (.18, .58, .46, .84), (.46, .16, .72, .42)]
    else:
        for x in g:
            x[still] = np.nan
    out = []
    for k in range(8, len(g), 3):
        d = pos[k] - pos[k - 8]
        m = cv2.warpAffine(g[k], np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]), (w, h), borderValue=float("nan"))
        for y0, x0, y1, x1 in corners:
            s = np.s_[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
            a, b = m[s], g[k - 8][s]
            ok = np.isfinite(a) & np.isfinite(b) & (abs(a) < 25) & (abs(b) < 25)
            if ok.sum() > .3 * ok.size:
                out.append(np.corrcoef(a[ok], b[ok])[0, 1])
    return float(np.nanmean(out)) if len(out) > 20 else 0.0


def faint_rim(paths):
    """The sight's own frame, dark against the wall that the spray starts on."""
    import cv2, numpy as np
    dark = np.mean([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY) < 30 for p in paths[20:60]], 0) > .15
    return cv2.dilate(dark.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def prep_faint(path, rim, wide=4):
    """Like prep_glass for walls with little on them: weak marks count as much as strong ones,
    and a tint over the whole picture or a dark roof does not hide it."""
    import cv2, numpy as np
    im = cv2.imread(path)
    if im is None:
        sys.exit("그림을 읽을 수 없습니다: %s" % path)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    s = np.s_[int(GLASS[0] * h):int(GLASS[2] * h), int(GLASS[1] * w):int(GLASS[3] * w)]
    d, top, see = im[..., 0].astype(int) - im[..., 2], im.max(2), ~rim[s]
    if not see.any():
        return np.zeros_like(g[s]), np.zeros_like(g[s])
    d = d - np.median(d[s][see])
    bad = (top > max(170, np.median(top[s][see]) + 75)) | (d > 30) | (d < -45) | rim
    m = (cv2.dilate(bad.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0).astype(np.float32)
    f = lambda x, k: cv2.GaussianBlur(x, (0, 0), k) / np.maximum(cv2.GaussianBlur(m, (0, 0), k), 1e-3)
    a = (f(g * m, 1.2) - f(g * m, wide)) * m
    a = np.clip(a / np.maximum(np.sqrt(f(a * a, 10)), .4), -3, 3) * m
    return a[s], m[s]


def lines_up(p, pos):
    """How well frames .12 s apart match when moved by the measured path. 0 unless a path 3 px off is clearly worse."""
    import cv2, numpy as np
    h, w = p[0][0].shape
    out = []
    for k in range(8, len(p), 3):
        d, row = pos[k] - pos[k - 8], []
        for off in (-3, 0, 3):
            M = np.float32([[1, 0, -d[0]], [0, 1, -d[1] - off]])
            m = (cv2.warpAffine(p[k][1], M, (w, h)) > .99) & (p[k - 8][1] > 0)
            row.append(np.corrcoef(cv2.warpAffine(p[k][0], M, (w, h))[m], p[k - 8][0][m])[0, 1] if m.sum() > 600 else np.nan)
        out.append(row)
    out = np.array([r for r in out if np.isfinite(r).all()])
    if len(out) < 20:
        return 0.0
    low, at, high = out.mean(0)
    return float(at) if at > max(low, high) + .1 else 0.0


def track_faint(paths):
    rim = faint_rim(paths)
    pos, sure = follow(paths, None, lambda x: prep_faint(x, rim))
    n = seen_until(sure)
    return pos[:n], sure[:n], lines_up([prep_faint(x, rim, 5) for x in paths[:n]], pos)


def seen_until(sure):
    """Frames before the wall is lost for good: past its top there is only sky, and after the last shot no sight."""
    import numpy as np
    if not (sure > 1).any():
        return len(sure)
    n = np.where(sure > 1)[0][-1] + 1
    while n > 40 and (sure[n - 20:n] > 1).mean() < .7:
        n -= 1
    return n


def track(paths, still):
    pos, sure = follow(paths, still)
    if still is None:
        n = seen_until(sure)
        paths, pos, sure = paths[:n], pos[:n], sure[:n]
    return pos, sure, overlap(paths, pos, still)


SIGHT_STEP, SIGHT_BINS = 0.05, 12     # then one value for the rest of the spray


def spots(paths, t, cyan=False):
    """Small red (or cyan) spots near the middle, as (time, x, y) from the middle: the sight, and some sparks."""
    import cv2, numpy as np
    cv2.setNumThreads(1)
    out = []
    for p, x in zip(paths, t):
        im = cv2.imread(p).astype(int)
        h, w = im.shape[:2]
        b, g, r = (im[..., i] for i in range(3))
        red = ((g - r > 40) & (b - r > 40) & (g > 150)) if cyan else ((r - g > 60) & (r - b > 50) & (r > 140))
        red = red.astype(np.uint8)
        n, _, s, c = cv2.connectedComponentsWithStats(cv2.dilate(red, np.ones((2, 2), np.uint8)), connectivity=8)
        for i in range(1, n):
            cx, cy = c[i][0] - w / 2, c[i][1] - h / 2
            if 5 <= s[i, 4] <= 150 and max(s[i, 2], s[i, 3]) <= 15 and abs(cx) <= 30 and abs(cy) <= 50:
                out.append((x, cx, cy))
    return np.array(out).reshape(-1, 3)


def sight_of(sprays):
    """The sight while firing, from [(files, times)]: ((x, y) path, colour), or None if it cannot be told."""
    path, color = sight_path(sprays, False), "red"
    if path is None:
        path, color = sight_path(sprays, True), "cyan"
    return None if path is None else (path, color)


def sight_path(sprays, cyan):
    import cv2, numpy as np
    from multiprocessing import Pool
    with Pool(min(5, len(sprays))) as pool:
        found = pool.starmap(spots, [(f, t, cyan) for f, t in sprays], chunksize=1)
    rest = []
    for (_, t), A in zip(sprays, found):
        # The sight keeps to one place, sparks and blood do not
        m = A[(A[:, 0] > .3) & (A[:, 0] < 2.2)]
        H = np.histogram2d(m[:, 1], m[:, 2], bins=[np.arange(-30, 31, 3), np.arange(-51, 52, 3)])[0]
        H = cv2.blur(H, (3, 3))
        i, j = np.unravel_index(H.argmax(), H.shape)
        near = m[(abs(m[:, 1] + 28.5 - 3 * i) < 14) & (abs(m[:, 2] + 49.5 - 3 * j) < 14)]
        if len(set(near[:, 0])) > .5 * ((t > .3) & (t < 2.2)).sum() > 5:
            rest.append(np.median(near[:, 1:], 0))
    if len(rest) < max(2, .6 * len(sprays)):
        return None
    mid = np.median(rest, 0)
    if (abs(np.array(rest) - mid).max(1) < (10 if cyan else 6)).sum() < max(2, .6 * len(sprays)):
        return None
    A = np.vstack(found)
    A = A[(abs(A[:, 1] - mid[0]) < 14) & (abs(A[:, 2] - mid[1]) < 20)]
    path = []
    for k in range(SIGHT_BINS):
        m = A[(A[:, 0] >= k * SIGHT_STEP) & (A[:, 0] < (k + 1) * SIGHT_STEP), 1:]
        path.append(np.median(m, 0) if len(m) >= 5 else path[-1] if path else mid)
    path = np.array(path + [mid])
    path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
    return path.T if abs(path).max() <= 44 else None


def put_sight(gun, sight):
    for k in ("sight_ms", "sight_x", "sight_y", "sight_color"):
        gun.pop(k, None)
    if sight is None:
        print("조준점 위치는 재지 못했습니다. 조준 높이는 기본값(shoot_offset)을 씁니다.")
        return
    gun["sight_ms"] = round(SIGHT_STEP * 1000)
    path, color = sight
    gun["sight_x"], gun["sight_y"] = ([round(float(v), 1) for v in p] for p in path)
    if color != "red":
        gun["sight_color"] = color              # the program looks for red unless told otherwise
    print("조준점: 쏘는 동안 화면 중심에서 %s" % where(gun))


def where(gun):
    y = round(gun["sight_y"][-1])
    return "%dpx %s" % (abs(y), "아래" if y > 0 else "위") if y else "중심"


def sprays_of(folder, need, least):
    """Every aimed spray: (files, times, counts sent before each frame)"""
    import numpy as np
    with open(os.path.join(folder, "meta.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r.get("dy")]
    col = lambda k: np.array([float(r[k]) for r in rows])
    t, b, sent = col("capture_us") / 1e6, col("buttons").astype(int), np.c_[col("dx"), col("dy")]
    total = np.r_[np.zeros((1, 2)), np.cumsum(sent, 0)]
    fire = (b & 3) == 3
    edge = np.r_[True, np.diff(t) > .1]
    sprays = []
    for i in np.where(fire & (edge | ~np.r_[False, fire[:-1]]))[0]:
        j = i
        while j + 1 < len(t) and fire[j + 1] and not edge[j + 1]:
            j += 1
        if t[j] - t[i] >= need:
            # About 60 frames a second: closer frames hardly differ, and the lags below are in frames
            keep = [i]
            for k in range(i + 1, j + 1):
                if t[k] - t[keep[-1]] > .0145:
                    keep.append(k)
            sprays.append(np.array(keep))
    if len(sprays) < least:
        sys.exit("조준하고 %.1f초 넘게 쏜 연사가 %d번뿐입니다. %d번 이상(권장 5번) 필요합니다." % (need, len(sprays), least))
    return [([os.path.join(folder, "images", rows[k]["filename"]) for k in s], t[s] - t[s[0]], total[s] - total[s[0]]) for s in sprays]


def tracks_of(folder, need=1.0, least=3):
    """Every aimed spray: (time, scene path in px, counts sent before each frame)"""
    from multiprocessing import Pool
    sprays = sprays_of(folder, need, least)
    files = [s[0] for s in sprays]
    fine = lambda sure, fit: (sure[1:] > 1).mean() > .8 and fit > .3
    with Pool(min(5, len(sprays))) as pool:
        still = still_mask(pool.map(still_part, files, chunksize=1))
        found = pool.starmap(track, [(f, still) for f in files], chunksize=1)
        if sum(fine(*f[1:]) for f in found) < least:
            print("  조준경 유리 안쪽만 보고 다시 잽니다.")
            found = pool.starmap(track, [(f, None) for f in files], chunksize=1)
        if sum(fine(*f[1:]) for f in found) < least:
            print("  벽 무늬가 흐려 다른 방법으로 다시 잽니다.")
            found = pool.map(track_faint, files, chunksize=1)
    out = []
    for n, ((_, x, sent), (pos, sure, fit)) in enumerate(zip(sprays, found), 1):
        good = fine(sure, fit)
        x, sent = x[:len(pos)], sent[:len(pos)]
        print("  %d번째 연사: %.1f초, 벽 자국 일치 %.2f, 끝에서 %+dpx%s" % (n, x[-1], fit, pos[-1, 1], "" if good else "  (뺌: 제대로 재지 못함)"))
        if good:
            out.append((x, pos, sent))
    if len(out) < least:
        sys.exit("제대로 잰 연사가 %d번보다 적습니다. 무늬가 있는 벽에 다시 쏴 주세요." % least)
    return out


def top_end(tracks):
    """The view falls back once the magazine is empty: when it was last near the top, in every spray.
    Not the top itself: some guns kick up at once and then stay there."""
    return min(x[p[:, 1] >= p[:, 1].max() - max(.03 * p[:, 1].max(), 10)][-1] for x, p in tracks)


def measure(folder, px):
    import numpy as np
    tracks = [(x, p + px * s) for x, p, s in tracks_of(folder)]        # add back what the program cancelled
    end = top_end(tracks)
    grid = np.arange(0, end + 1e-9, STEP)
    return grid, np.array([[np.interp(grid, x, p[:, k]) for k in (1, 0)] for x, p in tracks])


def tune(folder, gun, px):
    """Add to the curve what is still left on screen. (up, side, left before, spread)"""
    import numpy as np
    step = gun["step_ms"] / 1000
    grid = np.arange(len(gun["up"])) * step
    tracks = tracks_of(folder, .6 * grid[-1], 2)
    for x, _, s in tracks:
        want = np.interp(x[-1], grid, gun["up"]) / px
        if abs(s[-1, 1] - want) > .15 * abs(want) + 10:
            sys.exit("녹화 때 내린 양이 이 총의 값과 다릅니다(%d, 예상 %d). 이 총을 골라 --no-aim 으로 녹화했는지 확인해 주세요." % (s[-1, 1], want))
    # The last shots may come after the end of the curve, which was cut at the shortest spray
    more = np.arange(grid[-1] + step, top_end([(x, p + px * s) for x, p, s in tracks]) + 1e-9, step)
    grid = np.r_[grid, more]
    old = {k: np.r_[gun[k], np.full(len(more), gun[k][-1])] for k in ("up", "side")}
    end = min(x[-1] for x, _, _ in tracks)
    left = np.array([[np.interp(np.minimum(grid, end), x, p[:, k]) for k in (1, 0)] for x, p, _ in tracks])
    w = np.ones(5) / 5
    smooth = lambda v: np.convolve(np.pad(v, 2, mode="edge"), w, "valid")
    add = np.array([smooth(v) for v in left.mean(0)])
    add[:, 0] = 0
    if left[:, 0].std(0, ddof=1).max() > 40:
        sys.exit("연사마다 결과가 너무 다릅니다. 마우스를 건드리지 않고 다시 쏴 주세요.")
    return old["up"] + add[0], old["side"] + add[1], left


def pick(name, path, d):
    """Choose by number. Enter keeps the current one."""
    names = dict(enumerate(d["guns"], 1))
    names[0] = NONE
    now = d["active"] or NONE
    print("총 고르기 (%s)" % name)
    for n, g in names.items():
        print("  %d) %s%s" % (n, g, "   <- 지금" if g == now else ""))
    while True:
        try:
            s = input("번호 (그냥 Enter: %s): " % now).strip()
        except EOFError:
            s = ""
            print()
        except KeyboardInterrupt:
            print()
            sys.exit(130)
        if not s:
            break
        if s.isascii() and s.isdigit() and int(s) in names:
            now = names[int(s)]
            d = load(path)                                          # may have changed while the menu was open
            d["active"] = "" if now == NONE else now
            save(path, d)
            break
        print("0에서 %d 사이의 번호를 넣어 주세요." % (len(names) - 1))
    print("총: %s" % now)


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
    worn = []
    if a[:1] == ["measure"] and "--parts" in a:
        a, worn = a[:a.index("--parts")], a[a.index("--parts") + 1:] or [NONE]
    cmd = a[0] if a else "pick" if sys.stdin.isatty() else "help"
    if len(a) > 1:                       # an existing name in any case
        a[1] = next((g for g in d["guns"] if g.lower() == a[1].lower()), a[1])
    if cmd == "pick" and len(a) <= 1:
        if d["guns"]:
            pick(name, path, d)
        elif not a:
            print("%s: 잰 총이 없습니다. 재는 방법: ./gun.sh help" % name)
    elif cmd == "list" and len(a) == 1:
        print("프로필 %s" % name)
        for g, v in d["guns"].items():
            print("  %s %-12s %.1f초 동안 위로 %dpx (연사 %d번, 편차 %dpx), 조준점 %s" % ("*" if g == d["active"] else " ", g, (len(v["up"]) - 1) * v["step_ms"] / 1000, v["up"][-1], v["sprays"], v["spread_px"], where(v) if "sight_y" in v else "기본값"))
            if v.get("parts"):
                print("      파츠: %s" % ", ".join(label(d, p) for p in v["parts"]))
        print("  %s %-12s 반동을 내리지 않음" % (" " if d["active"] else "*", NONE))
        print("지금: %s" % (d["active"] or NONE))
    elif (cmd == "off" and len(a) == 1) or (cmd == "use" and a[1:] == [NONE]):
        d["active"] = ""
        save(path, d)
        print("%s: %s (반동을 내리지 않음)" % (name, NONE))
    elif cmd == "use" and len(a) == 2:
        if a[1] not in d["guns"]:
            sys.exit("재지 않은 총입니다: %s (잰 총: %s)" % (a[1], ", ".join(d["guns"]) or "없음"))
        d["active"] = a[1]
        save(path, d)
        print("%s: %s" % (name, a[1]))
    elif cmd == "remove" and len(a) == 2 and a[1] in d["guns"]:
        del d["guns"][a[1]]
        if d["active"] == a[1]:
            d["active"] = ""
        save(path, d)
        print("%s: %s 지움" % (name, a[1]))
    elif cmd == "parts" and len(a) == 1:
        if not d.get("parts"):
            print("%s: 파츠 배율이 없습니다." % name)
        for s, ps in slots(d).items():
            print("  %s: %s" % (s, ", ".join("%s %.2f배" % (label(d, p), d["parts"][p]["recoil"]) for p in ps)))
    elif cmd == "parts" and len(a) > 2 and a[1] in d["guns"]:
        parts, g = check_parts(d, a[2:]), d["guns"][a[1]]
        if "bare_up" not in g:
            sys.exit("파츠 없이 잰 값이 없는 총입니다. 다시 재 주세요: %s" % a[1])
        put_parts(d, g, parts)
        save(path, d)
        print("%s: %s. 끝에서 %dpx 내립니다." % (a[1], ", ".join(parts) or "파츠 없음", g["up"][-1]))
    elif cmd == "measure" and len(a) in (2, 3):
        if not re.fullmatch(r"\w([\w -]{0,28}\w)?", a[1]):
            sys.exit("총 이름은 글자, 숫자, 띄어쓰기, -, _ 만 쓸 수 있습니다.")
        if a[1] == NONE:
            sys.exit("'%s'은 반동을 끄는 이름이라 총 이름으로 쓸 수 없습니다." % NONE)
        parts = check_parts(d, worn) if worn else []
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
        d["guns"][a[1]] = {"step_ms": round(STEP * 1000), "sprays": len(m), "spread_px": round(spread)}
        put_curve(d, d["guns"][a[1]], up, side, parts)
        put_sight(d["guns"][a[1]], sight_of([s[:2] for s in sprays_of(folder, 1.0, 3)]))
        d["active"] = a[1]
        save(path, d)
        print("%s 로 저장하고 골랐습니다." % a[1])
    elif cmd == "sight" and len(a) > 2 and a[1] in d["guns"]:
        put_sight(d["guns"][a[1]], sight_of([s[:2] for f in a[2:] for s in sprays_of(f, 1.0, 1)]))
        save(path, d)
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
        put_curve(d, g, up, side, g.get("parts", []))
        save(path, d)
        print("%s 값을 고쳤습니다. 이제 끝에서 %dpx 내립니다." % (a[1], up[-1]))
    else:
        print(__doc__)
        sys.exit(0 if cmd in ("help", "-h", "--help") else 1)


if __name__ == "__main__":
    main()
