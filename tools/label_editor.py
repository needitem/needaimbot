#!/usr/bin/env python3
"""전수 라벨 검수 도구. 웹에서 박스를 추가/삭제/수정하고, 버튼으로 자동 라벨을 받는다.

사용법:
  python3 tools/label_editor.py datasets/ds_a [--port 8800] [--model engines/….onnx]

폰에서 쓰기 (같은 tailnet 의 기기만):
  tailscale serve --bg --https=8800 http://127.0.0.1:8800
  python3 tools/label_editor.py datasets/ds_a --host <이 PC>.<tailnet>.ts.net

자동 라벨:
  auto               로컬 검출 모델 (기본, 즉시)
  opus, codex, agy   에이전트 CLI. 이미지와 스킬만 들어 있는 샌드박스에서 실행 (label_agents.py)
스킬은 tools/label_skill/SKILL.md 이고, 고치면 다음 요청부터 적용된다. 화면에서도 고칠 수 있다.

저장 위치 (데이터셋 폴더):
  labels/              고친 라벨. 처음 고칠 때 원본을 labels_pre_review/ 에 복사한다
  review_progress.json 검수, 수정, 플래그 상태
  proposals/           자동 라벨과 일괄 작업의 라벨 결과. 화면에서 적용하고 저장해야 labels/ 에 들어간다
"""
import argparse, functools, json, os, re, shutil, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

import label_agents
from dataset import CLASSES, ENGINES, KEEP, Detector, clean_boxes, iou

PAGE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "label_editor.html")
MODEL = os.path.join(ENGINES, "sunxds_0.8.3_deltaforce_ft_v10_claude_320.onnx")
TYPES = {".bmp": "image/bmp", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
AGENTS = tuple(label_agents.MODELS)
DRAFTS = ("codex", "opus")  # the newest of their answers is shown instead of the label until the frame is reviewed
STATES = ("reviewed", "modified", "flagged", "excluded")
THIRD = os.environ.get("LABEL_THIRD", "codex")  # third opinion where opus and the local model differ
AT_ONCE = 4  # agent runs at the same time, for each engine
BATCH_AT_ONCE = 4
LOOKS = 3  # closer looks for one picture, at boxes that the local model found and the agent did not
LIMIT = re.compile(r"usage limit|hit your .{0,20}limit|limit reached|rate.?limit|quota|out of credits|too many requests|\b429\b", re.I)


def write_atomic(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


class Dataset:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.name = os.path.basename(self.path)
        self.lock = threading.RLock()
        self.images = {}
        for split in ("train", "val"):
            folder = os.path.join(self.path, "images", split)
            for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
                stem, ext = os.path.splitext(f)
                if ext.lower() in TYPES:
                    self.images[f"{split}/{stem}"] = os.path.join(folder, f)
        self.progress = self.file("review_progress.json")
        saved = {}
        if os.path.isfile(self.progress):
            with open(self.progress) as f:
                saved = json.load(f)
        self.state = {s: set(saved.get(s, [])) for s in STATES}
        self.drafts = {k for k in self.images if any(e in self.proposals(k) for e in DRAFTS)}
        self.clashes = {k for k in self.drafts if self.clash(self.proposals(k))}
        self.size = functools.lru_cache(None)(self._size)
        # Boxes found beforehand by a model that only exists as a TensorRT engine: {key: [[x1,y1,x2,y2,score,class]]}
        self.candidates = {}
        if os.path.isfile(self.file("candidates.json")):
            with open(self.file("candidates.json")) as f:
                self.candidates = json.load(f)
        # Frames whose draft was saved without a person looking at it.
        self.accepted_path = self.file("auto_accepted.json")
        self.accepted = set()
        if os.path.isfile(self.accepted_path):
            with open(self.accepted_path) as f:
                self.accepted = set(json.load(f))

    def accept(self, key, engine):
        """Saves the engine's draft as the reviewed label, unless a person has to look at the frame."""
        with self.lock:
            if key in self.clashes or any(key in self.state[s] for s in STATES):
                return False
            self.update(key, self.proposals(key)[engine]["boxes"], reviewed=True)
            self.accepted.add(key)
            write_atomic(self.accepted_path, json.dumps(sorted(self.accepted), indent=1))
            return True

    @staticmethod
    def clash(answers):
        """True if the newest draft has a place that the engines do not agree on."""
        drafts = [answers[e] for e in DRAFTS if e in answers]
        last = max(drafts, key=lambda a: a.get("time", 0)) if drafts else {}
        return bool(last.get("doubt", last.get("missed")))

    def file(self, *parts):
        return os.path.join(self.path, *parts)

    def _size(self, key):
        with Image.open(self.images[key]) as im:
            return im.size

    def picture(self, key):
        with Image.open(self.images[key]) as im:
            return im.convert("RGB")

    def boxes(self, key, folder="labels"):
        w, h = self.size(key)
        out, path = [], self.file(folder, key + ".txt")
        if os.path.isfile(path):
            with open(path) as f:
                for line in f:
                    if line.strip():
                        c, *q = line.split()
                        x, y, bw, bh = (float(v) for v in q[:4])
                        out.append({"cls": int(c), "xyxy": [round(v, 2) for v in (
                            (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)]})
        return out

    def original(self, key):
        """The boxes before the first change made here."""
        changed = os.path.isfile(self.file("labels_pre_review", key + ".txt"))
        return self.boxes(key, "labels_pre_review" if changed else "labels")

    def is_original(self, key, boxes):
        size, old = self.size(key), self.original(key)
        return len(old) == len(boxes) and all(
            a["cls"] == b["cls"] and all(abs(min(max(v, 0), size[i % 2]) - w) < 0.06
                                         for i, (v, w) in enumerate(zip(a["xyxy"], b["xyxy"])))
            for a, b in zip(old, boxes))

    def proposals(self, key):
        path = self.file("proposals", key + ".json")
        if not os.path.isfile(path):
            return {}
        with open(path) as f:
            return json.load(f)

    def propose(self, key, engine, result):
        with self.lock:
            write_atomic(self.file("proposals", key + ".json"),
                         json.dumps({**self.proposals(key), engine: result}, ensure_ascii=False))
            if engine in DRAFTS:
                self.drafts.add(key)
                (self.clashes.add if self.clash(self.proposals(key)) else self.clashes.discard)(key)

    def update(self, key, boxes=None, **flags):
        with self.lock:
            if boxes is not None:
                w, h = self.size(key)
                path, old = self.file("labels", key + ".txt"), self.file("labels_pre_review", key + ".txt")
                if os.path.isfile(path) and not os.path.isfile(old):
                    os.makedirs(os.path.dirname(old), exist_ok=True)
                    shutil.copy2(path, old)
                same, rows = self.is_original(key, boxes), []
                for b in boxes:
                    x1, y1, x2, y2 = b["xyxy"]
                    rows.append(f"{b['cls']} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
                if same and os.path.isfile(old):
                    shutil.copy2(old, path)  # exactly as it was, without rounding
                else:
                    write_atomic(path, "".join(rows))
                flags["modified"] = not same
            for name, on in flags.items():
                (self.state[name].add if on else self.state[name].discard)(key)
            write_atomic(self.progress, json.dumps({s: sorted(v) for s, v in self.state.items()}, indent=1))
            if "excluded" in flags:
                self.write_lists()

    def write_lists(self):
        """train.txt and val.txt for dataset.yaml: every picture but the excluded ones. No file is removed."""
        for split in ("train", "val"):
            write_atomic(self.file(split + ".txt"), "".join(
                f"./images/{split}/{os.path.basename(p)}\n" for k, p in self.images.items()
                if k.startswith(split + "/") and k not in self.state["excluded"]))


def missed(boxes, rows):
    """The local model's boxes (score >= KEEP) that no box of the same class in `boxes` covers."""
    out = []
    for r in rows:
        same = [b["xyxy"] for b in boxes if b["cls"] == int(r[5])]
        if r[4] >= KEEP and not (same and iou(np.array([r[:4]]), np.array(same, float)).max() >= 0.2):
            out.append([round(float(v), 2) for v in r[:5]] + [int(r[5])])
    return out


class Labeler:
    """Runs the engines. Agent runs wait in a queue; their results go to the data set's proposals."""
    def __init__(self, ds, model):
        self.ds, self.model, self.detector, self.third_off = ds, model, None, ""
        self.lock, self.jobs = threading.Lock(), {}
        self.pools = {e: ThreadPoolExecutor(AT_ONCE) for e in AGENTS}

    def detect(self, key):
        with self.lock:
            if self.detector is None:
                self.detector = {} if self.ds.candidates else Detector(self.model)
        if self.ds.candidates:
            return np.array(self.ds.candidates.get(key, []), float).reshape(-1, 6)
        return self.detector(self.ds.picture(key))

    def ask(self, engine, key):
        """An agent's answer; it also gets the local model's boxes to judge."""
        rows = self.detect(key)
        result = label_agents.ask(engine, self.ds.picture(key), rows)
        result["boxes"] = clean_boxes(result["boxes"], self.ds.size(key))
        self.auto(key, rows)
        for r in missed(result["boxes"], rows)[:LOOKS]:
            if not missed(result["boxes"], [r]):
                continue  # an earlier second look added it
            more = label_agents.look_again(engine, self.ds.picture(key), result["boxes"], r)
            new = clean_boxes(more["boxes"], self.ds.size(key))
            result["boxes"] += [b for b in new if missed(result["boxes"], [[*b["xyxy"], 1, b["cls"]]])]
            result["note"] = f"{result['note']} | again {CLASSES[r[5]]}: {more['note']}"[:700]
        result["missed"] = missed(result["boxes"], rows)
        if engine == "opus":
            result["doubt"] = self.second_opinion(key, result, rows)
        self.ds.propose(key, engine, {**result, "time": int(time.time())})

    def third(self, key, boxes, r):
        """Whether THIRD sees a person (or head) at `r` that is not in `boxes`, and why."""
        if self.third_off:
            raise label_agents.AgentError(self.third_off)
        said = label_agents.look_again(THIRD, self.ds.picture(key), boxes, r)
        return not missed(clean_boxes(said["boxes"], self.ds.size(key)), [[*r[:4], 1, r[5]]]), said["note"]

    def second_opinion(self, key, result, rows):
        """What stays open after THIRD looked at each place where opus and the local model differ.

        Only a place where it sides against opus, or could not answer, is left for the user.
        """
        seen = [{"cls": int(r[5]), "xyxy": list(r[:4])} for r in rows]
        asks = [("missed", r) for r in result["missed"]]
        asks += [("extra", [*b["xyxy"], 0, 0]) for b in result["boxes"] if b["cls"] == 0 and missed(seen, [[*b["xyxy"], 1, 0]])]
        doubt = []
        for kind, r in asks[:LOOKS]:
            rest = [b for b in result["boxes"] if kind == "missed" or b["xyxy"] != r[:4]]
            try:
                yes, note = self.third(key, rest, r)
            except Exception as e:
                if LIMIT.search(str(e)):
                    self.third_off = str(e)[:200]
                yes, note = None, f"답 없음: {str(e)[:80]}"
            if yes is None or yes == (kind == "missed"):
                doubt.append({"kind": kind, "box": [round(float(v), 1) for v in r[:4]], "cls": int(r[5]), "third": yes})
            result["note"] = f"{result['note']} | {THIRD} {CLASSES[int(r[5])]} {'?' if yes is None else 'yes' if yes else 'no'}: {note}"[:1000]
        # A player of the existing label that is neither in the answer nor looked at above.
        known = [{"cls": int(r[5]), "xyxy": list(r[:4])} for _, r in asks]
        for b in self.ds.boxes(key):
            if b["cls"] == 0 and missed(result["boxes"] + known, [[*b["xyxy"], 1, 0]]):
                doubt.append({"kind": "label", "box": [round(v, 1) for v in b["xyxy"]], "cls": 0, "third": None})
        return doubt

    def auto(self, key, rows=None):
        rows = self.detect(key) if rows is None else rows
        result = {"boxes": [{"cls": int(r[5]), "xyxy": [round(float(v), 1) for v in r[:4]]} for r in rows if r[4] >= KEEP],
                  "note": "", "time": int(time.time())}
        self.ds.propose(key, "auto", result)
        return result

    def start(self, engine, key):
        with self.lock:
            if self.jobs.get((engine, key), {}).get("state") in ("wait", "run"):
                return
            self.jobs[engine, key] = {"state": "wait"}
        self.pools[engine].submit(self.run, engine, key)

    def run(self, engine, key):
        self.set(engine, key, state="run")
        try:
            self.ask(engine, key)
            self.set(engine, key, state="done")
        except Exception as e:
            print(f"[editor] {key} {engine}: {e}", file=sys.stderr, flush=True)
            self.set(engine, key, state="error", error=str(e)[:300] or type(e).__name__)

    def set(self, engine, key, **job):
        with self.lock:
            self.jobs[engine, key] = job

    def status(self):
        with self.lock:
            return [{"engine": e, "key": k, **j} for (e, k), j in self.jobs.items()]


class Batch:
    """Asks one agent for every frame from a starting one that is not reviewed and has no answer yet.

    Answers are kept as proposals, so a stopped batch goes on where it was when it is started again.
    """
    def __init__(self, ds, ask):
        self.ds, self.ask, self.lock, self.live = ds, ask, threading.Lock(), 0
        self.engine, self.total, self.done, self.failed, self.error, self.stopped = "", 0, [], 0, "", True

    def start(self, engine, first, count, redo, accept=False):
        with self.lock:
            if self.live:
                raise ValueError("이미 실행 중입니다")
            skill = label_agents.skill_id(label_agents.read_skill())
            keys = [k for k in list(self.ds.images)[first:]
                    if k not in self.ds.state["reviewed"] and self.wanted(engine, k, skill if redo else None)][:count]
            self.engine, self.total, self.done, self.failed, self.error = engine, len(keys), [], 0, ""
            self.stopped, self.row, self.queue = False, 0, iter(keys)
            self.live, self.accept = BATCH_AT_ONCE, accept
        for _ in range(BATCH_AT_ONCE):
            threading.Thread(target=self.work, daemon=True).start()

    def wanted(self, engine, key, skill):
        """No answer yet, or, when `skill` is given, one that was made with another skill."""
        old = self.ds.proposals(key).get(engine)
        return old is None or skill is not None and old.get("skill") != skill

    def stop(self, error=""):
        with self.lock:
            self.stopped, self.error = True, self.error or error

    def work(self):
        try:
            while True:
                with self.lock:
                    key = None if self.stopped else next(self.queue, None)
                if key is None:
                    return
                if key in self.ds.state["reviewed"]:
                    with self.lock:
                        self.total -= 1
                    continue
                try:
                    self.ask(self.engine, key)
                    if self.accept:
                        self.ds.accept(key, self.engine)
                    with self.lock:
                        self.done.append(key)
                        self.row = 0
                except Exception as e:
                    print(f"[batch] {key}: {e}", file=sys.stderr, flush=True)
                    with self.lock:
                        self.failed += 1
                        self.row += 1
                        row = self.row
                    if LIMIT.search(str(e)) or row >= 6:
                        self.stop(str(e)[:300])
        finally:
            with self.lock:
                self.live -= 1

    def status(self, since=0):
        with self.lock:
            return {"engine": self.engine, "live": self.live > 0, "stopping": self.stopped and self.live > 0,
                    "total": self.total, "done": len(self.done), "failed": self.failed, "error": self.error,
                    "keys": self.done[since:], "clash": [k for k in self.done[since:] if k in self.ds.clashes],
                    "accepted": [k for k in self.done[since:] if k in self.ds.accepted]}


def make_handler(ds, labeler, batch, hosts):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def send(self, body, code=200, kind="application/json", cache="no-store"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            # Another web site open in the same browser must not get in here.
            return (self.headers.get("Host") or "").rsplit(":", 1)[0] in hosts

        def do_GET(self):
            if not self.local():
                return self.send({}, 403)
            if self.path == "/":
                with open(PAGE, "rb") as f:
                    return self.send(f.read(), kind="text/html; charset=utf-8")
            if self.path == "/api/frames":
                with ds.lock:
                    return self.send({"name": ds.name, "classes": CLASSES, "frames": [
                        {"key": k, **{s: k in ds.state[s] for s in STATES}, "draft": k in ds.drafts,
                         "clash": k in ds.clashes, "accepted": k in ds.accepted} for k in ds.images]})
            if self.path == "/api/jobs":
                return self.send(labeler.status())
            m = re.fullmatch(r"/api/batch(?:\?since=(\d{1,6}))?", self.path)
            if m:
                return self.send(batch.status(int(m[1] or 0)))
            if self.path == "/api/skill":
                text = label_agents.read_skill()
                return self.send({"text": text, "id": label_agents.skill_id(text)})
            m = re.fullmatch(r"/(image|api/frame)/(.+)", self.path)
            if not m or m[2] not in ds.images:
                return self.send({}, 404)
            if m[1] == "image":
                path = ds.images[m[2]]
                with open(path, "rb") as f:
                    return self.send(f.read(), kind=TYPES[os.path.splitext(path)[1].lower()], cache="max-age=86400")
            self.send({"size": ds.size(m[2]), "boxes": ds.boxes(m[2]), "original": ds.original(m[2]),
                       "proposals": ds.proposals(m[2])})

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
            except ValueError:
                size = -1
            if not self.local() or self.headers.get("Content-Type") != "application/json" or not 0 < size < 200000:
                self.close_connection = True
                return self.send({"error": "거부됨"}, 403)
            try:
                d = json.loads(self.rfile.read(size))
                if self.path == "/api/skill":
                    if not isinstance(d["text"], str) or not d["text"].strip():
                        raise ValueError("빈 스킬")
                    write_atomic(label_agents.SKILL, d["text"])
                    return self.send({"id": label_agents.skill_id(d["text"])})
                if self.path == "/api/batch":
                    if d.get("stop"):
                        batch.stop()
                    elif d["engine"] in AGENTS and type(d["from"]) is int and 0 <= d["from"] < len(ds.images) \
                            and type(d["count"]) is int and d["count"] > 0:
                        batch.start(d["engine"], d["from"], d["count"], d.get("redo") is True, d.get("accept") is True)
                    else:
                        raise ValueError("batch")
                    return self.send(batch.status())
                m = re.fullmatch(r"/api/(frame|label/(\w+))/(.+)", self.path)
                if not m or m[3] not in ds.images:
                    return self.send({"error": "없는 주소"}, 404)
                key = m[3]
                if m[1] == "frame":
                    flags = {s: d[s] for s in ("reviewed", "flagged", "excluded") if s in d}
                    if not all(isinstance(v, bool) for v in flags.values()):
                        raise ValueError("state")
                    boxes = clean_boxes(d["boxes"], ds.size(key)) if "boxes" in d else None
                    ds.update(key, boxes, **flags)
                    return self.send({"modified": key in ds.state["modified"]})
                if m[2] == "auto":
                    return self.send(labeler.auto(key))
                if m[2] not in AGENTS:
                    return self.send({"error": "없는 엔진"}, 404)
                labeler.start(m[2], key)
                self.send({"ok": True})
            except (ValueError, KeyError, TypeError) as e:
                self.send({"error": f"잘못된 요청: {e}"}, 400)

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    p.add_argument("--port", type=int, default=8800)
    p.add_argument("--model", default=MODEL, help="auto 에 쓸 onnx 모델")
    p.add_argument("--host", action="append", default=[], help="이 이름으로 들어오는 접속도 허용 (tailscale serve)")
    a = p.parse_args()
    own = os.path.join(a.dataset, "SKILL.md")  # a data set of another game has its own rules
    if os.path.isfile(own):
        label_agents.SKILL = os.path.abspath(own)
    if not os.path.isfile(a.model):
        sys.exit(f"[editor] 모델 없음: {a.model}")
    ds = Dataset(a.dataset)
    if not ds.images:
        sys.exit(f"[editor] 이미지 없음: {ds.path}/images/{{train,val}}")
    if os.path.isfile(ds.file("train.txt")):
        ds.write_lists()  # pictures may have been added
    labeler = Labeler(ds, a.model)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(ds, labeler, Batch(ds, labeler.ask), {"127.0.0.1", "localhost", *a.host}))
    print(f"[editor] {ds.name}: {len(ds.images)}장, 검수 {len(ds.state['reviewed'])}장\n"
          f"[editor] http://127.0.0.1:{a.port}   원격: ssh -L {a.port}:localhost:{a.port} <이 PC>", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
