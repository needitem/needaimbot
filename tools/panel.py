"""실행 화면. 상태를 제자리에 보여 주고 키로 총, 조준, 녹화를 바꾼다. needaimbot.sh 가 부른다.

  panel.py <프로그램 pid> <로그 파일> <프로필> [프로그램 옵션...]

끝낼 때: 0 = 사용자가 끔, 3 = 프로그램이 스스로 끝남.
"""
import json, os, re, select, signal, sys, termios, time, tty, unicodedata

import gun_recoil as gun

KEYS = "123456789bdefghijkmnopstuvwy"            # not a (aim), r (record), l (log), q (quit)
PART_KEYS = "zxc"                                # one for each slot of the chosen gun
STATUS = re.compile(r"\[Simple\] FPS:([\d.]+) aim:(\w+) shoot:(\w+) drop:(\d+)(?: gun:(.*?))?(?= sens:|\s*$)")
CONTROL = re.compile(r"\[Control\] aim:(\w+) record:(\w+)")
PROBLEM = re.compile(r"error|fail|lost|disconnect|unplug|warning|full|stopped", re.I)
# Printed on every start or stop, and nothing to do about them
USUAL = re.compile(r"SCHED_FIFO|realtime|full cuda graph|full gpu|button streaming stopped|stopped capture", re.I)


def alive(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rsplit(")", 1)[1].split()[0] not in "ZX"
    except (OSError, IndexError):
        return False


def fit(s, width):
    """Cut to the screen; Korean letters are two columns wide."""
    out, n = "", 0
    for c in s:
        n += 2 if unicodedata.east_asian_width(c) in "WF" else 1
        if n > width:
            break
        out += c
    return out


class Log:
    def __init__(self, path):
        self.f = open(path, encoding="utf-8", errors="replace", newline="")
        self.rest, self.lines, self.problems = "", [], []
        self.status, self.at = None, 0.0
        self.control = {}                        # what the program says is on

    def read(self):
        parts = re.split(r"[\r\n]", self.rest + self.f.read())
        self.rest = parts.pop()
        # The status line has no line end until the next one comes
        for s in parts + [self.rest]:
            m = STATUS.search(s)
            if m and m.groups() + (s,) != self.status:
                self.status, self.at = m.groups() + (s,), time.time()
        for s in parts:
            # Other messages may follow the status on the same line
            s = re.sub(r"^\s*sens:x[\d.]+/x[\d.]+", "", STATUS.sub("", s))
            s = re.sub(r"[\x00-\x1f\x7f]", "", s).strip()
            m = CONTROL.search(s)
            if m:
                self.control = {"aim": m[1] == "on", "record": m[2] == "on"}
            if s:
                self.lines = (self.lines + [s])[-200:]
                if PROBLEM.search(s) and not USUAL.search(s):
                    self.problems = (self.problems + [s])[-3:]


def screen(name, want, log, path, d, started, show_log, note):
    size = os.get_terminal_size()
    t = int(time.time() - started)
    head = "%s   %d:%02d:%02d" % (name, t // 3600, t // 60 % 60, t % 60)
    out = ["\x1b[1m" + fit(head, size.columns - 1) + "\x1b[0m"]
    running = None
    if log.status is None:
        out.append("시작하는 중...")
    else:
        fps, aim, shoot, drop, running, _ = log.status
        s = "%s fps   조준 버튼 %s   발사 %s" % (fps.split(".")[0], "ON " if aim == "ON" else "off", "ON " if shoot == "ON" else "off")
        if int(drop):
            s += "   놓친 화면 %s" % drop
        if float(fps) < 1:
            s += "   화면이 들어오지 않음 (게임 PC 확인)"
        out.append(s)
    now = log.control
    out.append("")
    for k, label, key, off in (("a", "조준", "aim", " (적을 따라가지 않고 총 반동만 내림)"), ("r", "녹화", "record", "")):
        s = "  %s  %s %s" % (k, label, "켜짐" if now[key] else "꺼짐" + off)
        if now[key] != want[key]:
            s += "   바꾸는 중..." if time.time() - note[2] < 4 else "   바뀌지 않음 (l 로 로그 확인)"
        # Unusual states stand out: not aiming, or filling the disk
        s = fit(s, size.columns - 1)
        out.append("\x1b[33m" + s + "\x1b[0m" if now[key] != (key == "aim") else s)
    out += ["", "총"]
    names, now = list(d["guns"]), d["active"]
    for k, g in list(zip(KEYS, names)) + [("0", "")]:
        s = fit("%s %s  %s" % (">" if g == now else " ", k, g or gun.NONE + " (반동을 내리지 않음)"), size.columns - 1)
        out.append("\x1b[7m" + s + " \x1b[0m" if g == now else s)
    g = d["guns"].get(d["active"], {})
    if d.get("parts") and "bare_up" in g:
        out += ["", "파츠"]
        for k, (slot, ps) in zip(PART_KEYS, gun.slots(d).items()):
            on = next((gun.label(d, p) for p in g["parts"] if p in ps), gun.NONE)
            out.append(fit("  %s  %s: %s" % (k, slot, on), size.columns - 1))
    # The program picks the file up within a second
    if log.status is not None and (running or "").strip() != now and time.time() - note[1] > 3:
        out.append("프로그램은 아직 '%s' 입니다" % ((running or "").strip() or gun.NONE))
    out.append("")
    for s in log.problems:
        out.append("\x1b[33m! " + fit(s, size.columns - 3) + "\x1b[0m")
    out.append(fit("숫자: 총 바꾸기   %sa: 조준   r: 녹화   l: 로그 %s   q: 끄기" % ("zxc: 파츠 바꾸기   " if d.get("parts") else "", "닫기" if show_log else "보기"), size.columns - 1))
    if show_log:
        room = max(0, size.lines - len(out) - 3)
        out += ["", fit(os.path.relpath(path, gun.ROOT), size.columns - 1)] + [fit(s, size.columns - 1) for s in log.lines[-room:] if room]
    return "\x1b[H" + "".join(s + "\x1b[K\r\n" for s in out[:size.lines - 1]) + "\x1b[J"


def main():
    pid, path, name, opts = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
    try:                                         # keep clear of the cores that aim (4-7)
        os.sched_setaffinity(0, {0, 1, 2, 3} & os.sched_getaffinity(0) or os.sched_getaffinity(0))
        os.nice(10)
    except OSError:
        pass
    guns = os.path.join(gun.ROOT, "guns", name + ".json")
    log, started, show_log, note = Log(path), time.time(), False, ("", 0.0, 0.0)
    want = {"aim": "--no-aim" not in opts, "record": "--record-aim" in opts}
    log.control = dict(want)                     # until the program reports a change
    control = os.path.splitext(path)[0] + ".control"
    d = {"active": "", "guns": {}}

    def leave(*_):
        raise KeyboardInterrupt
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, leave)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    code = 0
    try:
        tty.setcbreak(fd)
        sys.stdout.write("\x1b[?1049h\x1b[?25l")
        while True:
            if not alive(pid):
                code = 3
                break
            log.read()
            try:
                d = gun.load(guns)
            except ValueError:
                pass                             # being edited: keep what we have
            sys.stdout.write(screen(name, want, log, path, d, started, show_log, note))
            sys.stdout.flush()
            if not select.select([fd], [], [], .5)[0]:
                continue
            keys = os.read(fd, 64).decode(errors="ignore")
            if not keys:
                break                            # the terminal is gone
            if keys[0] == "\x1b":
                continue                         # arrows and the like
            for k in keys.lower():
                pick = dict(zip(KEYS, d["guns"]))
                if k == "q":
                    raise KeyboardInterrupt
                if k == "l":
                    show_log = not show_log
                elif k == "0" or k in pick:
                    d["active"] = pick.get(k, "")
                    gun.save(guns, d)
                    note = (d["active"], time.time(), note[2])
                elif k in PART_KEYS:
                    g, ss = d["guns"].get(d["active"], {}), list(gun.slots(d))
                    if "bare_up" in g and PART_KEYS.index(k) < len(ss):
                        gun.put_parts(d, g, gun.next_part(d, g, ss[PART_KEYS.index(k)]))
                        gun.save(guns, d)
                elif k in "ar":
                    key = {"a": "aim", "r": "record"}[k]
                    # From what is really on: a recording may have stopped by itself
                    want = dict(log.control, **({} if time.time() - note[2] > 4 else want))
                    want[key] = not want[key]
                    with open(control + ".new", "w") as f:
                        json.dump(want, f)
                    os.replace(control + ".new", control)
                    note = (note[0], note[1], time.time())
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        if os.path.exists(control):
            os.remove(control)
        sys.stdout.write("\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()
    if code:
        log.read()
        print("프로그램이 끝났습니다. 마지막 로그:")
        print("\n".join("  " + s for s in log.lines[-15:]))
    print("로그: %s" % path)
    sys.exit(code)


if __name__ == "__main__":
    main()
