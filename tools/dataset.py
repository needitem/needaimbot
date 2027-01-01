#!/usr/bin/env python3
"""녹화(--record-aim)를 학습 데이터로 만든다. 순서대로 실행한다.

  ./needaimbot.sh deltaforce --record-aim   조준하는 동안의 화면을 녹화
  ./dataset.sh                              장면 고르기 -> 자동 라벨 -> 검수 화면
  ./dataset.sh save                         검수한 장면을 묶어 Google Drive에 올리기

그 밖의 명령:
  ./dataset.sh list                         녹화 목록과 진행 상태
  ./dataset.sh fetch [폴더]                 Drive의 데이터셋 전체를 내려받아 풀기 (학습할 때)

옵션:
  --rec 폴더     가장 최근 것이 아닌 다른 녹화
  --max N        고를 장면 수 (기본 300)
  --no-sam       몸 상자를 SAM 윤곽에 맞추는 단계를 건너뛴다 (300장에 20분쯤 걸림)
  --redo         장면을 다시 고른다. 지금까지 한 검수는 지워진다
  --port N       검수 화면 포트 (기본 8765)
  --val          save: 학습용이 아니라 검증용으로 넣는다. 녹화 하나는 통째로 한쪽에만 들어간다
  --skip         save: 검수하지 않은 장면은 빼고 올린다
  --no-upload    save: 파일만 만들고 올리지 않는다
  --replace      save: Drive에 이미 있는 같은 녹화를 바꾼다

녹화 원본은 고치지 않는다. 작업 내용은 녹화 폴더의 review.json 에 저장된다.
"""
import argparse, csv, io, json, os, re, subprocess, sys, tarfile, threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RECORDS = os.path.join(ROOT, "inference_pc/datasets/record")
ENGINES = os.path.join(ROOT, "engines")
PAGE = os.path.join(ROOT, "tools/dataset_review.html")
SAM = os.path.join(ENGINES, "sam2.1_base_plus")  # huggingface.co/onnx-community/sam2.1-hiera-base-plus-ONNX, onnx/*
REMOTE = os.environ.get("AIM_DATASET_REMOTE", "gpersonal:aim-dataset")
CLASSES = ("player", "head")
KEEP, DOUBT, SEE = 0.30, 0.50, 0.15   # used as a label / sure / a hint that something is there


def die(msg):
    sys.exit(f"[dataset] {msg}")


# ---------------------------------------------------------------- recordings
def recordings():
    out = []
    for game in sorted(os.listdir(RECORDS)) if os.path.isdir(RECORDS) else []:
        folder = os.path.join(RECORDS, game)
        for stamp in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if os.path.isfile(os.path.join(folder, stamp, "meta.csv")):
                out.append(os.path.join(folder, stamp))
    return sorted(out, key=os.path.basename)


def find_recording(arg):
    if arg:
        rec = os.path.realpath(arg)
        if not os.path.isfile(os.path.join(rec, "meta.csv")):
            die(f"녹화 폴더가 아닙니다 (meta.csv 없음): {rec}")
        return rec
    found = recordings()
    if not found:
        die("녹화가 없습니다. 먼저 ./needaimbot.sh <게임> --record-aim 으로 녹화하세요.")
    return found[-1]


def names_of(rec):
    game, stamp = os.path.basename(os.path.dirname(rec)), os.path.basename(rec)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", game) or not re.fullmatch(r"[A-Za-z0-9_-]+", stamp):
        die(f"폴더 이름에 쓸 수 없는 글자가 있습니다: {game}/{stamp}")
    return game, stamp


def read_meta(rec):
    rows = []
    with open(os.path.join(rec, "meta.csv"), newline="") as f:
        for r in csv.DictReader(f):
            name = r.get("filename") or ""
            # The last line may be cut off if the program was killed.
            if None in r.values() or not re.fullmatch(r"frame_\d+\.bmp", name):
                continue
            if os.path.isfile(os.path.join(rec, "images", name)):
                rows.append(r)
    if not rows:
        die(f"읽을 수 있는 장면이 없습니다: {rec}")
    return rows


def load_image(rec, name):
    with Image.open(os.path.join(rec, "images", name)) as im:
        return im.convert("RGB")


def state_path(rec):
    return os.path.join(rec, "review.json")


def load_state(rec):
    try:
        with open(state_path(rec)) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def save_state(rec, state):
    tmp = state_path(rec) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, state_path(rec))


# ---------------------------------------------------------------- picking
def pick(rec, rows, limit):
    """Indices of at most `limit` frames that all look different from each other."""
    def thumb(r):
        try:
            im = load_image(rec, r["filename"]).convert("L").resize((24, 24), Image.BILINEAR)
        except OSError:
            return None
        return np.asarray(im, np.float32).ravel()

    with ThreadPoolExecutor() as ex:
        thumbs = list(ex.map(thumb, rows))
    good = [i for i, t in enumerate(thumbs) if t is not None]
    if not good:
        die("그림 파일을 읽을 수 없습니다.")
    T = np.stack([thumbs[i] for i in good])
    T -= T.mean(1, keepdims=True)  # a flash alone is not a new scene

    def select(threshold, stop):
        kept = np.empty_like(T)
        chosen = []
        for i, t in enumerate(T):
            if not chosen or np.abs(kept[:len(chosen)] - t).mean(1).min() > threshold:
                kept[len(chosen)] = t
                chosen.append(i)
                if len(chosen) > stop:
                    break
        return chosen

    low, high = 6.0, 128.0  # below 6 grey levels two frames look the same
    chosen = select(low, limit)
    if len(chosen) > limit:
        chosen = [0]
        for _ in range(9):
            mid = (low + high) / 2
            trial = select(mid, limit)
            if len(trial) > limit:
                low = mid
            else:
                high, chosen = mid, trial
    return [good[i] for i in chosen]


# ---------------------------------------------------------------- detecting
def model_for(game):
    """The .onnx next to the engine that this game uses."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import profile_store
    cfg = profile_store.load(profile_store.CFG)
    engine = cfg.get("profiles", {}).get(game, {}).get("engine_path") or cfg.get("engine_path") or ""
    path = os.path.join(ENGINES, re.sub(r"_fp16\w*\.engine$", ".onnx", os.path.basename(engine)))
    if not path.endswith(".onnx") or not os.path.isfile(path):
        die(f"'{game}' 모델의 onnx 파일이 없습니다: {path}")
    return path


def iou(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda q: (q[:, 2:] - q[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


class Detector:
    def __init__(self, path):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.size = int(self.input.shape[2])

    def __call__(self, im):
        """Rows of x1,y1,x2,y2,score,class in image pixels."""
        w, h = im.size
        x = np.asarray(im.resize((self.size, self.size), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255
        out = self.session.run(None, {self.input.name: x})[0][0]
        if out.shape[0] != 4 + len(CLASSES):
            die(f"모르는 모델 출력 형식입니다: {out.shape}")
        out = out.T.astype(np.float64)
        found = []
        for c in range(len(CLASSES)):
            o = out[out[:, 4 + c] > SEE]
            o = o[(-o[:, 4 + c]).argsort()]
            box = np.c_[o[:, :2] - o[:, 2:4] / 2, o[:, :2] + o[:, 2:4] / 2] * ([w / self.size, h / self.size] * 2)
            box = np.clip(box, 0, [w, h, w, h])
            kept = []
            for i in range(len(box)):
                if (box[i, 2:] - box[i, :2]).min() < 1:
                    continue
                if not kept or iou(box[i:i + 1], box[kept]).max() < 0.5:
                    kept.append(i)
            found += [[*box[i], o[i, 4 + c], c] for i in kept]
        return np.array(found).reshape(-1, 6)


# ---------------------------------------------------------------- scope reticle
class Reticles:
    """Erases the round reticle of a scope before a picture is labelled.

    Models take the ring for a part of the person when it touches the head, and stretch the box up to it
    (by 11-15 px of 160 in the 2026-12-24 recording). Only the copy used for labelling is changed.
    Other reticle shapes are not found.
    """
    ANGLES = np.arange(48) * 2 * np.pi / 48
    SURE, LIKELY = 0.8, 0.55  # on its own / where this recording usually has its ring

    def __init__(self, pictures):
        """`pictures`: a sample of the recording, to learn where its ring usually is."""
        self.grid, self.usual = {}, None
        with ThreadPoolExecutor(4) as ex:
            found = np.array(list(ex.map(self.find, pictures))).reshape(-1, 4)
        sure = found[found[:, 3] > self.SURE]
        if len(sure) >= max(3, 0.05 * len(found)):
            self.usual = np.median(sure[:, :3], 0)

    def find(self, im):
        """x, y, radius and score (0 to 1.1) of the best thin bright circle around the middle."""
        g = np.asarray(im, np.float32).max(2)  # reticles are often pure red or green
        h, w = g.shape
        u = min(h, w) / 160
        ca, sa = np.cos(self.ANGLES), np.sin(self.ANGLES)
        if (h, w) not in self.grid:
            c = np.arange(-14, 14.1) * u
            x, y, r = (v.reshape(-1, 1).astype(np.float32)
                       for v in np.meshgrid(c + w / 2, c + h / 2, np.arange(7, 20) * u, indexing="ij"))
            at = lambda q: (np.clip(np.rint(y + q * sa[::2]), 0, h - 1).astype(np.int32) * w
                            + np.clip(np.rint(x + q * ca[::2]), 0, w - 1).astype(np.int32))
            self.grid[h, w] = np.c_[x, y, r], at(r), at(r - 2.5 * u), at(r + 2.5 * u)
        place, on, inside, outside = self.grid[h, w]
        v = g.ravel()
        d = v[on] - np.maximum(v[inside], v[outside])
        rough = (d > 6).mean(1) + np.clip(d, 0, 40).mean(1) / 400

        def sample(x, y):
            x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
            i, j = x.astype(int), y.astype(int)
            fx, fy = x - i, y - j
            return ((g[j, i] * (1 - fx) + g[j, i + 1] * fx) * (1 - fy) + (g[j + 1, i] * (1 - fx) + g[j + 1, i + 1] * fx) * fy)

        best = (0.0, 0.0, 0.0, 0.0)
        e = np.arange(-1, 1.1, 0.5) * u
        shift = np.stack(np.meshgrid(e, e, e, indexing="ij"), -1).reshape(-1, 3)
        for k in np.argsort(-rough)[:3]:
            q = place[k] + shift
            ring = lambda dr: sample(q[:, :1] + (q[:, 2:] + dr) * ca, q[:, 1:2] + (q[:, 2:] + dr) * sa)
            d = ring(0) - np.maximum(ring(-2.5 * u), ring(2.5 * u))
            s = (d > 10).mean(1) + np.clip(d, 0, 40).mean(1) / 400
            if s.max() > best[3]:
                best = (*(float(a) for a in q[s.argmax()]), float(s.max()))
        return best

    def erase(self, im):
        """The picture without the ring, its four ticks and centre dot, and whether there was one."""
        if self.usual is None:
            return im, False
        w, h = im.size
        u = min(w, h) / 160
        x, y, r, score = self.find(im)
        off = np.hypot(x - self.usual[0], y - self.usual[1])
        if abs(r - self.usual[2]) > 1.6 * u or score < (self.LIKELY if off < 8 * u else self.SURE):
            return im, False
        gy, gx = np.mgrid[0:h, 0:w]
        dx, dy = np.abs(gx - x), np.abs(gy - y)
        far = np.hypot(dx, dy)
        hole = (np.abs(far - r) < 3.2 * u) | (far < 2.5 * u) | \
            ((np.minimum(dx, dy) < 2.5 * u) & (far > r - 4 * u) & (far < r + 7 * u))
        a = np.asarray(im, np.float32).copy()
        a[hole] = a[(far < r + 9 * u) & ~hole].mean(0)
        for _ in range(60):  # let the surroundings flow in
            p = np.pad(a, ((1, 1), (1, 1), (0, 0)), "edge")
            a[hole] = ((p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4)[hole]
        return Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8)), True


def blobs(mask):
    """`mask` without the pieces smaller than 3% of it (specks); an arm cut off by a strap stays."""
    parent, runs, last = [], [], []

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for y, line in enumerate(mask):
        edge = np.flatnonzero(np.diff(np.concatenate([[0], line.astype(np.int8), [0]])))
        now = []
        for a, b in zip(edge[::2], edge[1::2]):
            i = len(parent)
            parent.append(i)
            for a2, b2, j in last:
                if a < b2 and a2 < b:
                    parent[root(j)] = root(i)
            now.append((a, b, i))
            runs.append((y, a, b, i))
        last = now
    area = {}
    for _, a, b, i in runs:
        area[root(i)] = area.get(root(i), 0) + b - a
    out = np.zeros_like(mask)
    for y, a, b, i in runs:
        out[y, a:b] = area[root(i)] >= 0.03 * mask.sum()
    return out


class Outliner:
    """Moves the edges of body boxes to the outline that SAM finds inside them.

    Checked on 36 frames against the reviewed labels: body edges got closer, head boxes got worse
    (SAM does not split chin and neck the same way each time), so heads only get a new top edge.
    """
    def __init__(self):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 3)  # three pictures at a time
        self.encoder, self.decoder = (ort.InferenceSession(os.path.join(SAM, f), o, providers=["CPUExecutionProvider"])
                                      for f in ("vision_encoder.onnx", "prompt_encoder_mask_decoder.onnx"))

    def extents(self, im, boxes):
        x = np.asarray(im.resize((1024, 1024), Image.BICUBIC), np.float32) / 255
        x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype(np.float32).transpose(2, 0, 1)[None]
        feed = dict(zip([o.name for o in self.encoder.get_outputs()], self.encoder.run(None, {"pixel_values": x})))
        scale = np.array([*im.size, *im.size], np.float64)
        feed["input_boxes"] = (boxes / scale * 1024).astype(np.float32)[None]
        feed["input_points"] = np.zeros((1, 1, 0, 2), np.float32)
        feed["input_labels"] = np.zeros((1, 1, 0), np.int64)
        score, masks = self.decoder.run(["iou_scores", "pred_masks"], feed)
        out = []
        for s, m in zip(score[0], masks[0]):
            m = blobs(m[s.argmax()] > 0)
            y, x = np.nonzero(m)
            out.append(np.array([x.min(), y.min(), x.max() + 1, y.max() + 1]) / (m.shape[::-1] * 2) * scale if len(x) else None)
        return out

    def __call__(self, im, labels):
        """New labels, and whether some body moved so much that it needs a look."""
        if not any(b["cls"] == 0 for b in labels):
            return labels, False
        old = np.array([b["xyxy"] for b in labels], np.float64)
        seen = self.extents(im, old)
        new, far = old.copy(), False
        heads = [j for j, b in enumerate(labels) if b["cls"] == 1]
        for i, b in enumerate(labels):
            if b["cls"] != 0 or seen[i] is None:
                continue
            q, mine = seen[i].copy(), []
            for j in heads:
                if old[i, 0] <= (old[j, 0] + old[j, 2]) / 2 <= old[i, 2] and \
                        abs(old[j, 1] - old[i, 1]) < 0.15 * (old[i, 3] - old[i, 1]) and seen[j] is not None:
                    mine.append(j)
            if mine:  # the head is the top of the body; a gun on the back that sticks out higher is not
                h = np.array([seen[j] for j in mine])
                q = np.array([min(q[0], h[:, 0].min()), h[:, 1].min(), max(q[2], h[:, 2].max()), q[3]])
            if iou(q[None], old[i:i + 1])[0, 0] < 0.6:  # it outlined something else
                far = True
                continue
            far |= bool(np.abs(q - old[i]).max() > 0.05 * max(im.size))
            new[i] = q
            for j in mine:
                if seen[j][1] < old[j, 3] - 1:
                    new[j, 1] = seen[j][1]
        return [{"cls": b["cls"], "xyxy": [round(float(v), 1) for v in q]} for b, q in zip(labels, new)], far


def outline(rec, frames, reticles):
    fit, done = Outliner(), 0
    print("[dataset] 몸 상자를 윤곽에 맞추는 중 (SAM)...", flush=True)

    def one(name):
        return name, fit(reticles.erase(load_image(rec, name + ".bmp"))[0], frames[name]["boxes"])

    with ThreadPoolExecutor(3) as ex:
        for name, (boxes, far) in ex.map(one, frames):
            frames[name]["boxes"] = boxes
            if far:
                frames[name]["why"].append("윤곽과 많이 다른 몸 상자")
            done += 1
            print(f"\r[dataset] {done}/{len(frames)}", end="", flush=True)
    print()


def doubts(det, near, row, size):
    """Why a picture needs a careful look. `near`: detections in the frames next to it."""
    why = []
    label = det[det[:, 4] >= KEEP]
    if ((det[:, 4] >= SEE) & (det[:, 4] < DOUBT)).any():
        why.append("확신이 낮은 상자")
    heads, bodies = label[label[:, 5] == 1], label[label[:, 5] == 0]
    for h in heads:
        cx, cy = (h[0] + h[2]) / 2, (h[1] + h[3]) / 2
        if not ((bodies[:, 0] <= cx) & (cx <= bodies[:, 2]) & (bodies[:, 1] - 2 <= cy) & (cy <= bodies[:, 3])).any():
            why.append("몸이 없는 머리")
            break
    if len(bodies) > len(heads):
        why.append("머리가 없는 몸")
    for other in near:
        same = other[other[:, 4] >= KEEP]
        if len(same) != len(label):
            why.append("앞뒤 장면과 개수가 다름")
            break
        if any(np.abs((b[2:4] - b[:2]) - (same[j, 2:4] - same[j, :2])).max() > 3
               for b in label for j in [iou(b[None, :4], same[:, :4] + 1000 * np.abs(same[:, 5:6] - b[5]))[0].argmax()]):
            why.append("앞뒤 장면과 크기가 다름")
            break
    if row["has_target"] == "1" and len(label) == 0:
        why.append("녹화 때는 표적이 있었음")
    return why


def prepare(rec, limit, sam=True):
    game, _ = names_of(rec)
    rows = read_meta(rec)
    print(f"[dataset] {rec}\n[dataset] 장면 {len(rows)}장에서 서로 다른 것을 고르는 중...", flush=True)
    chosen = pick(rec, rows, limit)
    path = model_for(game)
    detect = Detector(path)
    print(f"[dataset] {len(chosen)}장 선택. {os.path.basename(path)} 로 모든 표적을 찾는 중...", flush=True)

    reticles = Reticles([load_image(rec, rows[i]["filename"]) for i in chosen])
    cache, erased = {}, set()

    def look(i):
        if i not in cache:
            try:
                im, was = reticles.erase(load_image(rec, rows[i]["filename"]))
                cache[i] = detect(im)
                if was:
                    erased.add(i)
            except OSError:
                cache[i] = None
        return cache[i]

    def neighbour(i, j):
        if not 0 <= j < len(rows):
            return False
        return abs(int(rows[i]["capture_us"]) - int(rows[j]["capture_us"])) < 15000

    frames = {}
    for n, i in enumerate(chosen, 1):
        im = load_image(rec, rows[i]["filename"])
        det = look(i)
        near = [look(j) for j in (i - 1, i + 1) if "capture_us" in rows[i] and neighbour(i, j)]
        boxes = [{"cls": int(d[5]), "xyxy": [round(float(v), 1) for v in d[:4]]} for d in det if d[4] >= KEEP]
        frames[rows[i]["filename"][:-4]] = {
            "size": im.size, "boxes": boxes, "why": doubts(det, [x for x in near if x is not None], rows[i], im.size), "done": ""}
        for old in [k for k in cache if k < i - 1]:
            del cache[old]
        if n % 25 == 0 or n == len(chosen):
            print(f"\r[dataset] {n}/{len(chosen)}", end="", flush=True)
    print()
    if reticles.usual is not None:
        print(f"[dataset] 원형 십자선이 있는 {len(erased & set(chosen))}장은 십자선을 지운 사본으로 상자를 맞춥니다. 저장하는 그림은 원본입니다.")
    if sam and os.path.isfile(os.path.join(SAM, "vision_encoder.onnx")):
        outline(rec, frames, reticles)
    elif sam:
        print(f"[dataset] SAM 모델이 없어 몸 상자를 보정하지 않습니다: {SAM}")
    # Doubtful ones first, each part in the order it was recorded.
    order = sorted(frames, key=lambda k: (not frames[k]["why"], k))
    state = {"model": os.path.basename(path), "order": order, "frames": frames}
    save_state(rec, state)
    print(f"[dataset] 주의해서 볼 장면 {sum(bool(f['why']) for f in frames.values())}장, 나머지 "
          f"{sum(not f['why'] for f in frames.values())}장")
    return state


# ---------------------------------------------------------------- reviewing
def clean_boxes(boxes, size):
    """Checked boxes, or ValueError."""
    if not isinstance(boxes, list) or len(boxes) > 50:
        raise ValueError("boxes")
    out = []
    for b in boxes:
        c, q = b["cls"], [float(v) for v in b["xyxy"]]
        if type(c) is not int or c not in (0, 1) or len(q) != 4 or not all(np.isfinite(q)):
            raise ValueError("box")
        x1, y1, x2, y2 = (min(max(v, 0.0), float(size[i % 2])) for i, v in enumerate(q))
        if x2 - x1 < 1 or y2 - y1 < 1:
            raise ValueError("box size")
        out.append({"cls": c, "xyxy": [round(v, 1) for v in (x1, y1, x2, y2)]})
    return out


def make_server(rec, state, port):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            # Another web site open in the same browser must not get in here.
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in ("127.0.0.1", "localhost")

        def do_GET(self):
            if not self.local():
                return self.send(403, {})
            if self.path == "/":
                with open(PAGE, "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if self.path == "/state":
                with lock:
                    return self.send(200, {"title": "/".join(names_of(rec)), **state})
            m = re.fullmatch(r"/image/(frame_\d+)", self.path)
            if m and m[1] in state["frames"]:
                buf = io.BytesIO()
                load_image(rec, m[1] + ".bmp").save(buf, "PNG")
                return self.send(200, buf.getvalue(), "image/png")
            self.send(404, {})

        def do_POST(self):
            if not self.local() or self.headers.get("Content-Type") != "application/json":
                return self.send(403, {})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size < 100000:
                    raise ValueError("length")
                d = json.loads(self.rfile.read(size))
                frame = state["frames"][d["name"]]
                if d["done"] not in ("", "ok", "drop"):
                    raise ValueError("done")
                boxes = clean_boxes(d["boxes"], frame["size"])
            except (ValueError, KeyError, TypeError):
                return self.send(400, {})
            with lock:
                frame["boxes"], frame["done"] = boxes, d["done"]
                save_state(rec, state)
            self.send(200, {"ok": True})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def progress(state):
    f = state["frames"].values()
    return sum(x["done"] == "ok" for x in f), sum(x["done"] == "drop" for x in f), sum(not x["done"] for x in f)


def review(rec, state, port):
    try:
        server = make_server(rec, state, port)
    except OSError as e:
        die(f"포트 {port} 를 열 수 없습니다 ({e.strerror}). --port 로 다른 번호를 주세요.")
    print(f"""
[dataset] 검수 화면: http://127.0.0.1:{port}
          원격이면 쓰는 PC에서 먼저:  ssh -L {port}:localhost:{port} <이 PC>
          하나 볼 때마다 저장된다. 끝나면 여기서 Ctrl+C""", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.server_close()
    ok, drop, left = progress(state)
    print(f"\n[dataset] 확인 {ok}, 버림 {drop}, 남음 {left}")
    print("[dataset] 다음: ./dataset.sh save" if not left else "[dataset] 이어서 하려면 ./dataset.sh 를 다시 실행하세요.")


# ---------------------------------------------------------------- saving
def rclone(*args):
    try:
        return subprocess.run(["rclone", *args], capture_output=True, text=True)
    except FileNotFoundError:
        die("rclone 이 없습니다.")


def yolo(boxes, size):
    w, h = size
    return "".join(f"{b['cls']} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
                   for b in boxes for x1, y1, x2, y2 in [b["xyxy"]])


def save(rec, a):
    state = load_state(rec) or die("아직 고른 장면이 없습니다. 먼저 ./dataset.sh 를 실행하세요.")
    ok, _, left = progress(state)
    if left and not a.skip:
        die(f"검수하지 않은 장면이 {left}장 있습니다. 마저 보거나, 빼고 올리려면 --skip 을 붙이세요.")
    if not ok:
        die("확인한 장면이 없습니다.")
    game, stamp = names_of(rec)
    tag, split = f"{game}_rec{stamp}", "val" if a.val else "train"
    archive = os.path.join(rec, f"rec_{game}_{stamp}.tar.xz")
    target = f"{REMOTE}/{os.path.basename(archive)}"

    with tarfile.open(archive + ".tmp", "w:xz") as tar:
        def add(name, data):
            info = tarfile.TarInfo(f"aim-dataset/{name}")
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
        for name in sorted(state["frames"]):
            f = state["frames"][name]
            if f["done"] != "ok":
                continue
            with open(os.path.join(rec, "images", name + ".bmp"), "rb") as im:
                add(f"images/{split}/{tag}_{name}.bmp", im.read())
            add(f"labels/{split}/{tag}_{name}.txt", yolo(f["boxes"], f["size"]).encode())
        with open(os.path.join(rec, "meta.csv"), "rb") as m:
            add(f"meta/{tag}/meta.csv", m.read())
    os.replace(archive + ".tmp", archive)
    print(f"[dataset] {ok}장을 {split} 용으로 묶음: {archive} ({os.path.getsize(archive) / 1e6:.1f} MB)")
    if a.no_upload:
        return

    there = rclone("lsf", REMOTE)
    if there.returncode:
        die("Drive에 연결할 수 없습니다. 로그인이 풀렸으면 rclone config reconnect gpersonal: 를 실행하세요.\n" + there.stderr[-400:])
    if os.path.basename(archive) in there.stdout.split("\n") and not a.replace:
        die("Drive에 이미 있습니다. 바꾸려면 --replace 를 붙이세요.")
    up = rclone("copyto", archive, target)
    if up.returncode:
        die("올리지 못했습니다.\n" + up.stderr[-400:])
    same = rclone("check", rec, REMOTE, "--one-way", "--include", "/" + os.path.basename(archive))
    if same.returncode:
        die("올린 파일이 원본과 다릅니다. 다시 실행하세요.\n" + same.stderr[-400:])
    print(f"[dataset] Drive에 올리고 원본과 같은 것을 확인함: {target}")


def fetch(folder):
    folder = os.path.abspath(folder or os.path.join(os.path.dirname(ROOT), "aim-dataset"))
    if os.path.exists(folder):
        die(f"이미 있습니다. 덮어쓰지 않으니 옮기거나 지운 뒤 다시 실행하세요: {folder}")
    part = folder + ".part"
    os.makedirs(part, exist_ok=True)
    print("[dataset] 내려받는 중...", flush=True)
    r = rclone("copy", REMOTE, part, "--include", "/*.tar.*")
    if r.returncode:
        die("내려받지 못했습니다.\n" + r.stderr[-400:])
    for f in sorted(os.listdir(part)):
        if ".tar." in f:
            path = os.path.join(part, f)
            if subprocess.run(["tar", "-xf", path, "-C", part, "--strip-components=1"]).returncode:
                die(f"풀지 못했습니다: {path}")
            os.remove(path)
    os.rename(part, folder)
    for s in ("train", "val"):
        stems = [{os.path.splitext(x)[0] for x in os.listdir(os.path.join(folder, k, s))} for k in ("images", "labels")]
        print(f"[dataset] {s}: 그림 {len(stems[0])}, 라벨 {len(stems[1])}, 짝이 없는 것 {len(stems[0] ^ stems[1])}")
    print(f"[dataset] {folder}")


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("command", nargs="?", default="run", choices=("run", "save", "list", "fetch", "help"))
    p.add_argument("folder", nargs="?")
    p.add_argument("--rec")
    p.add_argument("--max", type=int, default=300)
    p.add_argument("--port", type=int, default=8765)
    for flag in ("--no-sam", "--redo", "--val", "--skip", "--no-upload", "--replace", "-h", "--help"):
        p.add_argument(flag, action="store_true")
    a = p.parse_args()
    if a.command == "help" or a.h or a.help:
        return print(__doc__)
    if a.command == "fetch":
        return fetch(a.folder)
    if a.folder:
        die(f"모르는 값입니다: {a.folder} (다른 녹화는 --rec 로 지정)")
    if a.command == "list":
        for rec in recordings():
            s = load_state(rec)
            print("/".join(names_of(rec)), "| 확인 %d, 버림 %d, 남음 %d" % progress(s) if s else "| 시작 전")
        return
    rec = find_recording(a.rec)
    if a.command == "save":
        return save(rec, a)
    if a.max < 1:
        die("--max 는 1 이상이어야 합니다.")
    state = None if a.redo else load_state(rec)
    review(rec, state or prepare(rec, a.max, not a.no_sam), a.port)


if __name__ == "__main__":
    main()
