"""Asks an agent CLI (opus, codex, agy) for the boxes of one picture, inside a bubblewrap sandbox.

The sandbox holds the system libraries, the CLI, that CLI's own login file and a folder with the picture and the
skill. The repository, the data set and the rest of the home folder do not exist in it. The network stays on,
because the CLIs need it to reach their model.
"""
import base64, hashlib, io, json, os, re, signal, subprocess, tempfile

from PIL import Image, ImageDraw, ImageFont

HOME = os.path.expanduser("~")
SKILL = os.path.join(os.path.dirname(os.path.realpath(__file__)), "label_skill/SKILL.md")
CLASSES = ("player", "head")
TIMEOUT = int(os.environ.get("LABEL_TIMEOUT", 300))
MODELS = {"opus": os.environ.get("LABEL_OPUS_MODEL", "opus"),
          "codex": os.environ.get("LABEL_CODEX_MODEL", ""),
          "agy": os.environ.get("LABEL_AGY_MODEL", "gemini-4-hydrogen-low")}
LOGIN = {"opus": ".claude/.credentials.json", "codex": ".codex/auth.json",
         "agy": ".gemini/antigravity-cli/antigravity-oauth-token-unified"}
AGY_MARKS = (".gemini/antigravity-cli/antigravity-oauth-token-unified-session", ".gemini/antigravity-unified-session")
CODEX_OFF = ("shell_tool", "unified_exec", "apps", "browser_use", "computer_use", "image_generation", "hooks",
             "plugins", "multi_agent", "goals", "in_app_browser")
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["boxes", "note"],
    "properties": {
        "boxes": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["cls", "xyxy"],
            "properties": {"cls": {"type": "string", "enum": list(CLASSES)},
                           "xyxy": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}}}},
        "note": {"type": "string"}}}


class AgentError(Exception):
    pass


def read_skill():
    with open(SKILL, encoding="utf-8") as f:
        return f.read()


def skill_id(text):
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def view(im, area=None):
    """The picture, or its part `area` (x1,y1,x2,y2), enlarged with rulers in original pixels, as PNG bytes."""
    x0, y0 = area[:2] if area else (0, 0)
    if area:
        im = im.crop(area)
    w, h = im.size
    s, m = max(1, round(960 / max(w, h))), 34
    out = Image.new("RGB", (w * s + m, h * s + m), (24, 24, 24))
    out.paste(im.resize((w * s, h * s), Image.BICUBIC), (m, m))
    d, font = ImageDraw.Draw(out), ImageFont.load_default()
    step = 10 if max(w, h) <= 200 else 20 if max(w, h) <= 400 else 100
    for v in range(0, w + 1, step // 2):
        big = v % step == 0
        d.line([m + v * s, m - (9 if big else 5), m + v * s, m - 1], fill="white")
        if big:
            d.text((m + v * s - 8, 8), str(x0 + v), fill="white", font=font)
    for v in range(0, h + 1, step // 2):
        big = v % step == 0
        d.line([m - (9 if big else 5), m + v * s, m - 1, m + v * s], fill="white")
        if big:
            d.text((3, m + v * s - 6), str(y0 + v), fill="white", font=font)
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()


def sandbox(engine, work):
    login = os.path.join(HOME, LOGIN[engine])
    if not os.path.isfile(login):
        raise AgentError(f"{engine}: 로그인 파일이 없습니다. 터미널에서 먼저 로그인하세요")
    cmd = ["bwrap", "--unshare-all", "--share-net", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
           "--symlink", "usr/sbin", "/sbin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/home"]
    if os.path.isdir("/lib64"):
        cmd += ["--symlink", "usr/lib64", "/lib64"]
    for p in ("/etc/ssl", "/etc/ca-certificates", "/etc/hosts", "/etc/nsswitch.conf", "/etc/ld.so.cache", "/etc/alternatives"):
        cmd += ["--ro-bind-try", p, p]
    cmd += ["--ro-bind", os.path.realpath("/etc/resolv.conf"), "/etc/resolv.conf", "--dir", HOME]
    # Writable: a CLI that renews its login has to store the new one, or the login outside stops working.
    cmd += ["--bind", login, login, "--ro-bind", work, "/work", "--chdir", "/work"]
    if engine == "agy":  # empty files; without them it does not look at the login file
        for p in AGY_MARKS:
            cmd += ["--ro-bind-try", os.path.join(HOME, p), os.path.join(HOME, p)]
    for k, v in {"HOME": HOME, "PATH": "/opt/cli:/usr/bin:/bin", "LANG": "C.UTF-8", "TERM": "dumb"}.items():
        cmd += ["--setenv", k, v]
    return cmd


def hints(rows):
    """The local detector's boxes as text. `rows`: x1,y1,x2,y2,score,class."""
    lines = [f"- {CLASSES[int(r[5])]} [{', '.join(str(round(float(v))) for v in r[:4])}] {float(r[4]):.2f}"
             for r in sorted(rows, key=lambda r: -r[4])[:20]]
    return "\n\n# 이 이미지의 모델 후보\n" + ("\n".join(lines) or "없음") + "\n"


def command(engine, work, png, skill):
    """argv and stdin for the engine."""
    box = sandbox(engine, work)
    model = MODELS[engine]
    ask = "첨부한 이미지 한 장에 아래 스킬을 적용해 JSON으로만 답하라.\n\n" + skill
    if engine == "opus":
        exe = os.path.realpath(os.path.join(HOME, ".local/bin/claude"))
        argv = box + ["--ro-bind", exe, "/opt/cli/claude", "--setenv", "DISABLE_AUTOUPDATER", "1", "claude", "-p",
                      "--model", model, "--tools", "", "--restricted", "--safe-mode", "--strict-mcp-config",
                      "--no-session-persistence", "--input-format", "stream-json", "--output-format", "stream-json",
                      "--verbose", "--json-schema", json.dumps(SCHEMA)]
        msg = {"type": "user", "message": {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(png).decode()}},
            {"type": "text", "text": ask}]}}
        return argv, json.dumps(msg) + "\n"
    if engine == "codex":
        pkg = os.path.dirname(os.path.dirname(os.path.realpath(os.path.join(HOME, ".local/bin/codex"))))
        argv = box + ["--ro-bind", pkg, "/opt/codex", "node", "/opt/codex/bin/codex.js", "exec", "--ephemeral",
                      "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "-s", "read-only",
                      "--web-search", "disabled", "--no-subagents", "--color", "never"]
        for f in CODEX_OFF:
            argv += ["--disable", f]
        if model:
            argv += ["-m", model]
        return argv + ["--output-schema", "/work/schema.json", "-i", "/work/view.png", "-"], ask
    exe = os.path.realpath(os.path.join(HOME, ".local/bin/agy"))
    argv = box + ["--ro-bind", exe, "/opt/cli/agy", "agy", "--no-server", "--sandbox", "--mode", "plan",
                  "--output-format", "json", "--json-schema", "/work/schema.json"]
    if model:
        argv += ["--model", model]
    return argv + ["-p", "파일 보기 도구로 /work/view.png 만 열어 보라. 다른 도구는 쓰지 말라. " + ask], ""


def answer(engine, out):
    """The object with `boxes` from what the CLI printed."""
    if engine == "opus":
        for line in reversed(out.splitlines()):
            d = json.loads(line)
            if d.get("type") == "result":
                if d.get("is_error"):
                    raise AgentError(f"opus: {str(d.get('result'))[:200]}")
                return d.get("structured_output") or json.loads(d["result"])
        raise AgentError("opus: 결과가 없습니다")
    if engine == "agy":
        d = json.loads(out)
        out = d.get("structured_output") or d.get("response") or d.get("result") or d
        if isinstance(out, dict):
            return out
    m = re.search(r"\{.*\}", out, re.S)
    if not m:
        raise AgentError(f"{engine}: JSON 답이 없습니다")
    return json.loads(m[0])


def around(box, size, least=56):
    """A square around the box, inside the picture, on multiples of 10 so that the rulers read well."""
    side = min(int(max(least, 2 * max(box[2] - box[0], box[3] - box[1])) + 9) // 10 * 10, *size)
    return tuple(p for c, n in (((box[0] + box[2]) / 2, size[0]), ((box[1] + box[3]) / 2, size[1]))
                 for p in [min(max(int(c - side / 2) // 10 * 10, 0), n - side)]) + (side,)


def look_again(engine, im, first, row):
    """Boxes to add to the answer `first`, after a closer look at a detector box that it left out."""
    x, y, side = around(row[:4], im.size)
    have = "\n".join(f"- {CLASSES[b['cls']]} {[round(v) for v in b['xyxy']]}" for b in first) or "없음"
    text = ("\n\n# 다시 보기\n이 이미지는 전체가 아니라 한 부분을 확대한 것이다. 눈금은 원본 좌표다. "
            f"다른 탐지기는 {CLASSES[int(row[5])]} [{', '.join(str(round(float(v))) for v in row[:4])}] 를 "
            "찾았는데 첫 답에는 없다. 스킬의 \"다시 보기\" 규칙대로 그 자리만 판단한다.\n첫 답:\n" + have +
            "\n\n`boxes`에는 첫 답에 더할 박스만 쓴다. 더할 것이 없으면 빈 배열로 두고 이유를 `note`에 쓴다.\n")
    return run(engine, view(im, (x, y, x + side, y + side)), text)


def ask(engine, im, rows=()):
    """{"boxes": [{"cls": 0|1, "xyxy": [...]}], "note", "skill"}. `rows`: what the local detector found."""
    return run(engine, view(im), hints(rows))


def run(engine, png, extra):
    skill = read_skill()
    with tempfile.TemporaryDirectory(prefix="label_") as work:
        for name, data in (("view.png", png), ("SKILL.md", skill.encode()), ("schema.json", json.dumps(SCHEMA).encode())):
            with open(os.path.join(work, name), "wb") as f:
                f.write(data)
        argv, text = command(engine, work, png, skill + extra)
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, start_new_session=True)
        try:
            out, err = p.communicate(text, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            raise AgentError(f"{engine}: {TIMEOUT}초 안에 끝나지 않았습니다")
    if os.environ.get("LABEL_DEBUG"):
        print(out[-3000:], "\nSTDERR", err[-3000:])
    if p.returncode and engine != "opus":
        # codex prints the whole question to stderr, so its own error lines are picked out.
        lines = [x for x in dict.fromkeys(err.splitlines()) if re.match(r"\s*error\b", x, re.I)]
        raise AgentError(f"{engine}: 종료 코드 {p.returncode}: {(chr(10).join(lines) or err or out).strip()[-300:]}")
    try:
        d = answer(engine, out)
        boxes = [{"cls": CLASSES.index(b["cls"]), "xyxy": b["xyxy"]} for b in d["boxes"]]
    except (ValueError, KeyError, TypeError) as e:
        raise AgentError(f"{engine}: 답을 읽을 수 없습니다 ({type(e).__name__}) {(err or out).strip()[-200:]}")
    return {"boxes": boxes, "note": str(d.get("note", ""))[:300], "skill": skill_id(skill)}
