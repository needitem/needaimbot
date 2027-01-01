#!/usr/bin/env python3
"""라벨 품질을 자동 검증한다. 여러 모델의 다수결로 누락·오류 라벨을 찾는다.

사용법:
  python3 tools/audit_labels.py datasets/ds_a          전체 검증 (train+val)
  python3 tools/audit_labels.py datasets/ds_a --split train   train만
  python3 tools/audit_labels.py datasets/ds_a --apply         자동 수정 적용 (백업 생성)
  python3 tools/audit_labels.py datasets/ds_a --review        의심 케이스만 검수 화면으로 열기

결과:
  <dataset>/audit_report.json   검증 결과 (자동 수정 + 사람 확인 대상)
  <dataset>/labels_backup/      --apply 시 원본 라벨 백업
"""
import argparse, json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
ENGINES = os.path.join(ROOT, "engines")
CLASSES = ("player", "head")

MODELS = [
    "sunxds_0.8.3_320.onnx",
    "sunxds_0.8.3_deltaforce_ft_v10_claude_320.onnx",
    "sunxds_0.8.3_deltaforce_ft_v9_claude_320.onnx",
    "sunxds_0.8.3_deltaforce_ft_v8_claude_320.onnx",
]

CONF_DETECT = 0.20
CONF_SURE = 0.35
IOU_MATCH = 0.4
VOTE_ADD = 3       # 이 수 이상의 모델이 동의하면 자동 추가
VOTE_REMOVE = 0    # 모든 모델이 미탐지면 자동 제거 후보
HEAD_BODY_TOP = 0.25  # 몸 박스 상단 25% 내에 머리가 있어야 정상


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


class Detector:
    def __init__(self, path):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.size = int(self.input.shape[2])
        self.name = os.path.basename(path)

    def __call__(self, im):
        w, h = im.size
        x = np.asarray(im.resize((self.size, self.size), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255
        out = self.session.run(None, {self.input.name: x})[0][0]
        out = out.T.astype(np.float64)
        found = []
        for c in range(len(CLASSES)):
            o = out[out[:, 4 + c] > CONF_DETECT]
            o = o[(-o[:, 4 + c]).argsort()]
            box = np.c_[o[:, :2] - o[:, 2:4] / 2, o[:, :2] + o[:, 2:4] / 2] * ([w / self.size, h / self.size] * 2)
            box = np.clip(box, 0, [w, h, w, h])
            kept = []
            for i in range(len(box)):
                if (box[i, 2:] - box[i, :2]).min() < 1:
                    continue
                if not kept or iou_matrix(box[i:i + 1], box[kept]).max() < 0.5:
                    kept.append(i)
            found += [[*box[i], o[i, 4 + c], c] for i in kept]
        return np.array(found).reshape(-1, 6)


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
            cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            boxes.append({"cls": cls, "xyxy": [x1, y1, x2, y2]})
    return boxes


def save_label(label_path, boxes, img_w, img_h):
    with open(label_path, "w") as f:
        for b in boxes:
            x1, y1, x2, y2 = b["xyxy"]
            cx = (x1 + x2) / 2 / img_w
            cy = (y1 + y2) / 2 / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h
            f.write(f"{b['cls']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def check_box_sanity(boxes):
    issues = []
    heads = [b for b in boxes if b["cls"] == 1]
    bodies = [b for b in boxes if b["cls"] == 0]

    for i, h in enumerate(heads):
        x1, y1, x2, y2 = h["xyxy"]
        w, ht = x2 - x1, y2 - y1
        ratio = w / max(ht, 0.1)
        if ratio < 0.3 or ratio > 3.0:
            issues.append({"type": "bad_ratio", "cls": 1, "box": h["xyxy"], "ratio": round(ratio, 2)})

        hcx, hcy = (x1 + x2) / 2, (y1 + y2) / 2
        in_body = False
        for b in bodies:
            bx1, by1, bx2, by2 = b["xyxy"]
            body_h = by2 - by1
            if bx1 <= hcx <= bx2 and by1 - 2 <= hcy <= by1 + body_h * HEAD_BODY_TOP:
                in_body = True
                break
        if bodies and not in_body:
            issues.append({"type": "head_outside_body", "cls": 1, "box": h["xyxy"]})

    if bodies and not heads:
        issues.append({"type": "body_no_head", "count": len(bodies)})

    return issues


def audit_frame(stem, img_path, label_path, detectors):
    try:
        im = Image.open(img_path).convert("RGB")
    except OSError:
        return None
    img_w, img_h = im.size
    labels = load_label(label_path, img_w, img_h)
    label_arr = np.array([b["xyxy"] for b in labels]) if labels else np.zeros((0, 4))
    label_cls = np.array([b["cls"] for b in labels]) if labels else np.zeros(0, dtype=int)

    all_dets = []
    for det in detectors:
        result = det(im)
        all_dets.append(result)

    sanity = check_box_sanity(labels)

    missing = []  # 모델은 탐지했는데 라벨에 없는 것
    spurious = []  # 라벨에 있는데 모델이 전부 미탐지

    # --- 누락 탐지: 모델 다수결 ---
    vote_map = defaultdict(lambda: {"votes": 0, "boxes": [], "confs": [], "cls": -1})

    for dets in all_dets:
        if len(dets) == 0:
            continue
        det_boxes = dets[:, :4]
        det_cls = dets[:, 5].astype(int)
        det_conf = dets[:, 4]

        if len(label_arr) > 0:
            ious = iou_matrix(det_boxes, label_arr)
            matched = ious.max(1) > IOU_MATCH
        else:
            matched = np.zeros(len(det_boxes), dtype=bool)

        for i in range(len(det_boxes)):
            if matched[i]:
                continue
            if det_conf[i] < CONF_SURE:
                continue
            key = (int(det_cls[i]),
                   round(float(det_boxes[i, 0]), 0),
                   round(float(det_boxes[i, 1]), 0))
            entry = vote_map[key]
            entry["votes"] += 1
            entry["boxes"].append(det_boxes[i].tolist())
            entry["confs"].append(float(det_conf[i]))
            entry["cls"] = int(det_cls[i])

    for key, entry in vote_map.items():
        avg_box = np.mean(entry["boxes"], axis=0).tolist()
        avg_conf = np.mean(entry["confs"])
        missing.append({
            "cls": entry["cls"],
            "cls_name": CLASSES[entry["cls"]] if entry["cls"] < len(CLASSES) else "?",
            "box": [round(v, 1) for v in avg_box],
            "votes": entry["votes"],
            "avg_conf": round(avg_conf, 3),
            "auto": entry["votes"] >= VOTE_ADD,
        })

    # --- 오류 라벨: 모든 모델이 미탐지 ---
    for li in range(len(labels)):
        detected_by = 0
        for dets in all_dets:
            if len(dets) == 0:
                continue
            det_boxes = dets[:, :4]
            det_cls = dets[:, 5].astype(int)
            same_cls = det_boxes[det_cls == labels[li]["cls"]]
            if len(same_cls) > 0:
                ious = iou_matrix(label_arr[li:li+1], same_cls)
                if ious.max() > IOU_MATCH:
                    detected_by += 1
        if detected_by == 0:
            spurious.append({
                "cls": labels[li]["cls"],
                "cls_name": CLASSES[labels[li]["cls"]] if labels[li]["cls"] < len(CLASSES) else "?",
                "box": [round(v, 1) for v in labels[li]["xyxy"]],
                "detected_by": detected_by,
                "auto": True,
            })

    has_issue = bool(missing or spurious or sanity)
    action = "ok"
    if missing or spurious:
        auto_missing = [m for m in missing if m["auto"]]
        auto_spurious = [s for s in spurious if s["auto"]]
        review_missing = [m for m in missing if not m["auto"]]
        if auto_missing or auto_spurious:
            action = "auto_fix"
        if review_missing or sanity:
            action = "review"

    return {
        "stem": stem,
        "size": [img_w, img_h],
        "labels": len(labels),
        "missing": missing,
        "spurious": spurious,
        "sanity": sanity,
        "action": action,
    }


def run_audit(ds_path, split_filter=None):
    available = [m for m in MODELS if os.path.isfile(os.path.join(ENGINES, m))]
    if len(available) < 2:
        sys.exit(f"[audit] 모델이 2개 이상 필요합니다. 현재: {len(available)}")

    print(f"[audit] 모델 {len(available)}개 로드 중...", flush=True)
    detectors = [Detector(os.path.join(ENGINES, m)) for m in available]
    print(f"[audit] 로드 완료: {', '.join(d.name for d in detectors)}")

    splits = []
    for s in ("train", "val"):
        if split_filter and s != split_filter:
            continue
        img_dir = os.path.join(ds_path, "images", s)
        lbl_dir = os.path.join(ds_path, "labels", s)
        if os.path.isdir(img_dir):
            splits.append((s, img_dir, lbl_dir))

    results = {"models": available, "total": 0, "auto_fix": 0, "review": 0, "ok": 0, "frames": []}
    stats = defaultdict(int)

    for split, img_dir, lbl_dir in splits:
        stems = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir)
                        if f.endswith((".bmp", ".jpg", ".png")))
        print(f"[audit] {split}: {len(stems)}장 검증 중...", flush=True)

        done = 0
        for stem in stems:
            ext = ".bmp"
            for e in (".bmp", ".jpg", ".png"):
                if os.path.isfile(os.path.join(img_dir, stem + e)):
                    ext = e
                    break
            img_path = os.path.join(img_dir, stem + ext)
            lbl_path = os.path.join(lbl_dir, stem + ".txt")

            r = audit_frame(stem, img_path, lbl_path, detectors)
            if r is None:
                continue
            r["split"] = split
            results["total"] += 1
            results[r["action"]] += 1

            if r["action"] != "ok":
                results["frames"].append(r)
                for m in r["missing"]:
                    stats[f"missing_{m['cls_name']}_{'auto' if m['auto'] else 'review'}"] += 1
                for s in r["spurious"]:
                    stats[f"spurious_{s['cls_name']}"] += 1
                for s in r["sanity"]:
                    stats[f"sanity_{s['type']}"] += 1

            done += 1
            if done % 50 == 0 or done == len(stems):
                print(f"\r[audit] {split}: {done}/{len(stems)}", end="", flush=True)
        print()

    results["stats"] = dict(stats)
    return results


def apply_fixes(ds_path, report):
    backup_dir = os.path.join(ds_path, "labels_backup")
    fixed = 0

    for frame in report["frames"]:
        if frame["action"] not in ("auto_fix", "review"):
            continue

        auto_adds = [m for m in frame["missing"] if m["auto"]]
        auto_removes = [s for s in frame["spurious"] if s["auto"]]

        if not auto_adds and not auto_removes:
            continue

        split = frame["split"]
        stem = frame["stem"]
        lbl_path = os.path.join(ds_path, "labels", split, stem + ".txt")
        img_w, img_h = frame["size"]

        bak_dir = os.path.join(backup_dir, split)
        os.makedirs(bak_dir, exist_ok=True)
        if os.path.isfile(lbl_path):
            shutil.copy2(lbl_path, os.path.join(bak_dir, stem + ".txt"))

        boxes = load_label(lbl_path, img_w, img_h)

        remove_set = set()
        for s in auto_removes:
            for i, b in enumerate(boxes):
                if b["cls"] == s["cls"]:
                    bi = np.array([b["xyxy"]])
                    si = np.array([s["box"]])
                    if iou_matrix(bi, si)[0, 0] > 0.5:
                        remove_set.add(i)
        boxes = [b for i, b in enumerate(boxes) if i not in remove_set]

        for m in auto_adds:
            boxes.append({"cls": m["cls"], "xyxy": m["box"]})

        save_label(lbl_path, boxes, img_w, img_h)
        fixed += 1

    return fixed


def main():
    p = argparse.ArgumentParser(description="라벨 품질 자동 검증")
    p.add_argument("dataset", help="데이터셋 경로 (예: datasets/ds_a)")
    p.add_argument("--split", choices=("train", "val"), help="특정 split만 검증")
    p.add_argument("--apply", action="store_true", help="자동 수정 적용 (백업 생성)")
    p.add_argument("--review", action="store_true", help="의심 케이스 목록만 출력")
    a = p.parse_args()

    ds_path = os.path.abspath(a.dataset)
    if not os.path.isdir(ds_path):
        sys.exit(f"[audit] 데이터셋 경로가 없습니다: {ds_path}")

    report = run_audit(ds_path, a.split)

    report_path = os.path.join(ds_path, "audit_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[audit] === 검증 결과 ===")
    print(f"  전체: {report['total']}장")
    print(f"  문제 없음: {report['ok']}장")
    print(f"  자동 수정 가능: {report['auto_fix']}장")
    print(f"  사람 확인 필요: {report['review']}장")
    print(f"\n[audit] 세부:")
    for k, v in sorted(report["stats"].items()):
        print(f"  {k}: {v}")
    print(f"\n[audit] 보고서: {report_path}")

    if a.review:
        for frame in report["frames"]:
            if frame["action"] == "review":
                issues = []
                for m in frame["missing"]:
                    if not m["auto"]:
                        issues.append(f"  누락? {m['cls_name']} conf={m['avg_conf']} votes={m['votes']}")
                for s in frame["sanity"]:
                    issues.append(f"  형식: {s['type']}")
                if issues:
                    print(f"\n{frame['split']}/{frame['stem']}:")
                    for iss in issues:
                        print(iss)

    if a.apply:
        fixed = apply_fixes(ds_path, report)
        print(f"\n[audit] 자동 수정 적용: {fixed}장")
        print(f"[audit] 원본 백업: {os.path.join(ds_path, 'labels_backup')}")
        print(f"[audit] 사람 확인 대상은 --review 로 확인하세요")


if __name__ == "__main__":
    main()
