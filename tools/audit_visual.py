#!/usr/bin/env python3
"""audit_labels.py 결과를 이미지와 함께 보는 HTML 보고서를 만든다.

사용법:
  python3 tools/audit_visual.py datasets/ds_a
  python3 tools/audit_visual.py datasets/ds_a --port 8766   검수 화면으로 열기
"""
import argparse, base64, io, json, os, re, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
CLASSES = ("player", "head")

COLORS = {
    "label_body": (0, 200, 0),        # 현재 라벨 - 몸 (녹색)
    "label_head": (0, 200, 200),      # 현재 라벨 - 머리 (청록)
    "missing_auto": (0, 120, 255),    # 자동 추가 예정 (파랑)
    "missing_review": (255, 200, 0),  # 사람 확인 필요 (노랑)
    "spurious": (255, 50, 50),        # 자동 제거 예정 (빨강)
}


def load_label(label_path, img_w, img_h):
    boxes = []
    if not os.path.isfile(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, w, h = (float(x) for x in parts[1:5])
            boxes.append({
                "cls": cls,
                "xyxy": [(cx - w/2) * img_w, (cy - h/2) * img_h,
                         (cx + w/2) * img_w, (cy + h/2) * img_h],
            })
    return boxes


def draw_box(draw, xyxy, color, label="", dash=False):
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    if dash:
        for i in range(x1, x2, 6):
            draw.line([(i, y1), (min(i+3, x2), y1)], fill=color, width=2)
            draw.line([(i, y2), (min(i+3, x2), y2)], fill=color, width=2)
        for i in range(y1, y2, 6):
            draw.line([(x1, i), (x1, min(i+3, y2))], fill=color, width=2)
            draw.line([(x2, i), (x2, min(i+3, y2))], fill=color, width=2)
    else:
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
    if label:
        draw.text((x1 + 2, max(y1 - 11, 0)), label, fill=color)


def render_frame(ds_path, frame, scale=3):
    split = frame["split"]
    stem = frame["stem"]
    img_w, img_h = frame["size"]

    img_path = None
    for ext in (".bmp", ".jpg", ".png"):
        p = os.path.join(ds_path, "images", split, stem + ext)
        if os.path.isfile(p):
            img_path = p
            break
    if not img_path:
        return None

    im = Image.open(img_path).convert("RGB")
    im = im.resize((img_w * scale, img_h * scale), Image.NEAREST)
    draw = ImageDraw.Draw(im)
    s = scale

    labels = load_label(
        os.path.join(ds_path, "labels", split, stem + ".txt"), img_w, img_h)
    for b in labels:
        color = COLORS["label_body"] if b["cls"] == 0 else COLORS["label_head"]
        name = CLASSES[b["cls"]] if b["cls"] < len(CLASSES) else str(b["cls"])
        draw_box(draw, [v * s for v in b["xyxy"]], color, name)

    for m in frame.get("missing", []):
        color = COLORS["missing_auto"] if m["auto"] else COLORS["missing_review"]
        tag = f"+{m['cls_name']} v={m['votes']} c={m['avg_conf']}"
        draw_box(draw, [v * s for v in m["box"]], color, tag, dash=True)

    for sp in frame.get("spurious", []):
        tag = f"X {sp['cls_name']}"
        draw_box(draw, [v * s for v in sp["box"]], COLORS["spurious"], tag)

    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def make_html(ds_path, report):
    frames = report["frames"]
    auto_frames = [f for f in frames if f["action"] == "auto_fix"]
    review_frames = [f for f in frames if f["action"] == "review"]

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>라벨 검증 보고서</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ background: #111; color: #eee; font-family: system-ui; padding: 16px; }}
h1 {{ font-size: 20px; margin-bottom: 8px; }}
.summary {{ background: #222; padding: 12px; border-radius: 8px; margin-bottom: 16px; display: flex; gap: 24px; flex-wrap: wrap; }}
.stat {{ text-align: center; }}
.stat .n {{ font-size: 28px; font-weight: bold; }}
.stat .l {{ font-size: 12px; color: #999; }}
.legend {{ display: flex; gap: 16px; margin-bottom: 16px; flex-wrap: wrap; }}
.legend span {{ display: flex; align-items: center; gap: 4px; font-size: 13px; }}
.legend .dot {{ width: 14px; height: 14px; border-radius: 3px; }}
.tabs {{ display: flex; gap: 4px; margin-bottom: 12px; }}
.tab {{ padding: 8px 16px; background: #333; border: none; color: #ccc; cursor: pointer; border-radius: 6px 6px 0 0; font-size: 14px; }}
.tab.active {{ background: #444; color: #fff; }}
.section {{ display: none; }}
.section.active {{ display: block; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(500px, 1fr)); gap: 12px; }}
.card {{ background: #1a1a1a; border-radius: 8px; overflow: hidden; border: 1px solid #333; }}
.card.review {{ border-color: #c90; }}
.card.auto {{ border-color: #07f; }}
.card img {{ width: 100%; display: block; image-rendering: pixelated; }}
.card .info {{ padding: 8px 10px; font-size: 12px; }}
.card .info .name {{ font-weight: bold; font-size: 13px; }}
.issues {{ color: #f88; margin-top: 4px; }}
.issues span {{ display: inline-block; background: #322; padding: 1px 6px; border-radius: 3px; margin: 2px 2px 0 0; }}
</style></head><body>
<h1>라벨 검증 보고서 — {os.path.basename(ds_path)}</h1>
<div class="summary">
  <div class="stat"><div class="n">{report['total']}</div><div class="l">전체</div></div>
  <div class="stat"><div class="n" style="color:#0a0">{report['ok']}</div><div class="l">문제 없음</div></div>
  <div class="stat"><div class="n" style="color:#07f">{report['auto_fix']}</div><div class="l">자동 수정</div></div>
  <div class="stat"><div class="n" style="color:#c90">{report['review']}</div><div class="l">사람 확인</div></div>
</div>
<div class="legend">
  <span><div class="dot" style="background:rgb(0,200,0)"></div> 현재 몸 라벨</span>
  <span><div class="dot" style="background:rgb(0,200,200)"></div> 현재 머리 라벨</span>
  <span><div class="dot" style="background:rgb(0,120,255)"></div> 추가 예정 (자동)</span>
  <span><div class="dot" style="background:rgb(255,200,0)"></div> 추가? (확인 필요)</span>
  <span><div class="dot" style="background:rgb(255,50,50)"></div> 제거 예정</span>
</div>
<div class="tabs">
  <button class="tab active" onclick="show('review')">사람 확인 ({len(review_frames)})</button>
  <button class="tab" onclick="show('auto')">자동 수정 ({len(auto_frames)})</button>
</div>
<div id="sec-review" class="section active"><div class="grid" id="grid-review"></div></div>
<div id="sec-auto" class="section"><div class="grid" id="grid-auto"></div></div>
<script>
const DATA = {{FRAMES_JSON}};
function show(id) {{
  document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('sec-'+id).classList.add('active');
  event.target.classList.add('active');
}}
function renderCards(frames, gridId, cls) {{
  const grid = document.getElementById(gridId);
  frames.forEach(f => {{
    const card = document.createElement('div');
    card.className = 'card ' + cls;
    let issues = [];
    (f.missing||[]).forEach(m => {{
      const tag = m.auto ? '자동추가' : '확인필요';
      issues.push(tag + ': ' + m.cls_name + ' (votes=' + m.votes + ', conf=' + m.avg_conf + ')');
    }});
    (f.spurious||[]).forEach(s => issues.push('자동제거: ' + s.cls_name));
    (f.sanity||[]).forEach(s => issues.push('형식: ' + s.type));
    card.innerHTML = '<img src="/image/' + f.split + '/' + f.stem + '">'
      + '<div class="info"><div class="name">' + f.split + '/' + f.stem + ' (라벨 ' + f.labels + '개)</div>'
      + (issues.length ? '<div class="issues">' + issues.map(i => '<span>'+i+'</span>').join('') + '</div>' : '')
      + '</div>';
    grid.appendChild(card);
  }});
}}
const review = DATA.filter(f => f.action === 'review');
const auto = DATA.filter(f => f.action === 'auto_fix');
renderCards(review, 'grid-review', 'review');
renderCards(auto, 'grid-auto', 'auto');
</script></body></html>"""


def serve(ds_path, report, port):
    frames_by_key = {}
    for f in report["frames"]:
        frames_by_key[f"{f['split']}/{f['stem']}"] = f

    html = make_html(ds_path, report)
    frames_json = json.dumps(report["frames"], ensure_ascii=False)
    html = html.replace("{FRAMES_JSON}", frames_json)
    html_bytes = html.encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            m = re.fullmatch(r"/image/(train|val)/(frame_\d+)", self.path)
            if m:
                key = f"{m[1]}/{m[2]}"
                frame = frames_by_key.get(key)
                if frame:
                    png = render_frame(ds_path, frame)
                    if png:
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", str(len(png)))
                        self.send_header("Cache-Control", "max-age=3600")
                        self.end_headers()
                        self.wfile.write(png)
                        return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"""
[audit] 검수 화면: http://127.0.0.1:{port}
        원격이면:  ssh -L {port}:localhost:{port} <이 PC>
        끝나면 Ctrl+C""", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.server_close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", help="데이터셋 경로")
    p.add_argument("--port", type=int, default=8766)
    a = p.parse_args()

    ds_path = os.path.abspath(a.dataset)
    report_path = os.path.join(ds_path, "audit_report.json")
    if not os.path.isfile(report_path):
        sys.exit(f"[audit] 먼저 audit_labels.py 를 실행하세요: {report_path}")

    with open(report_path) as f:
        report = json.load(f)

    print(f"[audit] 문제 프레임 {len(report['frames'])}장 (자동 {report['auto_fix']}, 확인 {report['review']})")
    serve(ds_path, report, a.port)


if __name__ == "__main__":
    main()
