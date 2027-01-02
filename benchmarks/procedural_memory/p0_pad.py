"""P0 GTK controls in a private OSWorld guest. Dispatch belongs to the host runner."""

from concurrent.futures import ThreadPoolExecutor, wait
from http.client import HTTPConnection
from io import BytesIO
import json
import time

from .p0_guest import command
from .pilot.plan import opaque, require

# The private directory and all native identifiers live only in the disposable guest.
_LAUNCH = """
import os, subprocess, sys
nonce, case, program = sys.argv[1:]
directory = '/tmp/p0-pad-' + nonce
os.mkdir(directory, 0o700)
os.environ['GDK_BACKEND'] = 'x11'
subprocess.Popen([sys.executable, '-c', program, nonce, case], cwd=directory,
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                 start_new_session=True)
"""

_WINDOW = """
import gi, json, os, subprocess, sys
gi.require_version('Gtk', '3.0')
gi.require_version('GdkX11', '3.0')
from gi.repository import Gtk, Gdk, GdkPixbuf, GLib, GdkX11
nonce, case = sys.argv[1:]
windows = []
counts = []

def publish(filename, value):
    with open('new.json', 'w') as f:
        json.dump(value, f)
    os.replace('new.json', filename)

def create():
    index = len(windows)
    win = Gtk.Window(title='SkyProbe')
    win.set_role(nonce + str(index))
    win.set_position(Gtk.WindowPosition.CENTER)
    win.set_default_size(960, 640)
    win.move(480, 220)
    win.set_keep_above(True)
    win.set_decorated(False)
    win.fullscreen()
    image = Gtk.Image()
    button = Gtk.Button()
    # Keep the color witness outside the button's icon CSS (hover, active and focus).
    overlay = Gtk.Overlay()
    overlay.add(button)
    overlay.add_overlay(image)
    overlay.set_overlay_pass_through(image, True)

    def redraw():
        # Flush the fixture's real window without forcing a synthetic screen capture.
        surface = win.get_window()
        win.queue_draw()
        surface.invalidate_rect(None, True)
        surface.process_updates(True)
        Gdk.Display.get_default().sync()
        return False

    def paint(color):
        tile = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 640, 400)
        tile.fill(color)
        image.set_from_pixbuf(tile)
        if win.get_mapped():
            GLib.idle_add(redraw)
        return False

    def clicked(_):
        counts[index] += 1
        publish('counts.json', counts)
        if case != 'G04':
            win.set_title('SkyReceipt')
        if case == 'G02':
            GLib.timeout_add(3000, paint, 0x34CD62FF)
        elif case != 'G03':
            paint(0x34CD62FF)

    paint(0x5841CEFF)
    button.connect('clicked', clicked)
    win.add(overlay)
    windows.append(win)
    counts.append(0)
    win.realize()
    subprocess.run(['xprop', '-id', hex(win.get_window().get_xid()), '-f', '_NET_WM_BYPASS_COMPOSITOR',
                    '32c', '-set', '_NET_WM_BYPASS_COMPOSITOR', '1'], check=True)
    win.show_all()
    win.present()
    win.get_window().focus(Gdk.CURRENT_TIME)
    publish('counts.json', counts)
    publish('state.json', dict(pid=os.getpid(), ids=[w.get_window().get_xid() for w in windows]))

def replace():
    if not os.path.exists('replace'):
        return True
    windows[0].hide()
    create()
    return False

create()
if case == 'G05':
    GLib.timeout_add(250, replace)
Gtk.main()
"""

# Query the actual X11 title and focus by window identity. Never search arbitrary windows by text.
_READ = r"""
import json, os, re, subprocess, sys
nonce, index = sys.argv[1], int(sys.argv[2])
os.chdir('/tmp/p0-pad-' + nonce)
with open('state.json') as f:
    state = json.load(f)
ids = state['ids']
if not (len(ids) == len(set(ids)) == index + 1):
    sys.exit(1)
xid = ids[index]
def prop(*args):
    try:
        return subprocess.check_output(['xprop', *args], text=True, env=dict(os.environ, LC_ALL='C'))
    except (OSError, subprocess.CalledProcessError, UnicodeError):
        return ''

props = prop('-id', hex(xid), '_NET_WM_PID', 'WM_WINDOW_ROLE', '_NET_WM_NAME')
active = re.search(r'0x[0-9a-fA-F]+', prop('-root', '_NET_ACTIVE_WINDOW'))
title = re.search(r'^_NET_WM_NAME\([^)]+\) = "([^"]*)"$', props, re.M)
role = re.search(r'^WM_WINDOW_ROLE\([^)]+\) = "([0-9a-f]+)"$', props, re.M)
identity = ('_NET_WM_PID(CARDINAL) = ' + str(state['pid']) in props.splitlines()
            and role is not None and role[1] == nonce + str(index))
focus = None if not active or not props else identity and int(active[0], 16) == xid
count = None
try:
    with open('counts.json') as f:
        counts = json.load(f)
    if type(counts) is list and len(counts) == len(ids) and all(type(n) is int and n >= 0 for n in counts):
        count = sum(counts)
except (OSError, ValueError):
    pass
print(json.dumps(dict(focus=focus, original=xid == ids[0], count=count,
                      initial=title[1] == 'SkyProbe' if title else None,
                      changed=title[1] == 'SkyReceipt' if title else None)))
"""

_INITIAL = (88, 65, 206)
_FINAL = (52, 205, 98)


def _matches(frame, expected):
    from PIL import Image

    with Image.open(BytesIO(frame), formats=("PNG", "JPEG")) as source:
        require(source.size == (1920, 1080) and getattr(source, "n_frames", 1) == 1, "invalid frame")
        image = source.convert("RGB")
        distance = max(
            abs(a - b)
            for x in (880, 1040)
            for y in (480, 600)
            for a, b in zip(image.getpixel((x, y)), expected, strict=True)
        )
        if expected == _FINAL and distance >= 12:
            print("Pad maximum channel deviation", distance, flush=True)
        return distance < 12


def _pixels(guest, expected, timeout):
    require(guest.proc.poll() is None, "guest stopped")
    conn = HTTPConnection("127.0.0.1", guest.forwards[0], timeout=timeout)
    limit = 16 * 1024**2
    try:
        conn.request("GET", "/screenshot")
        with conn.getresponse() as reply:
            require(reply.status == 200, "missing screenshot")
            frame = reply.read(limit + 1)
            require(len(frame) <= limit, "oversize screenshot")
            match = _matches(frame, expected)
            # A different color cannot stand in for the known initial color.
            if expected == _FINAL and not match and not _matches(frame, _INITIAL):
                return None
            return match
    finally:
        conn.close()


class Pad:
    def __init__(self, guest, case, nonce):
        require(opaque(nonce) and case in ("G01", "G02", "G03", "G04", "G05"), "bad control")
        self.guest, self.case, self.nonce = guest, case, nonce
        self._replacement = False
        self._prepared = False
        self._inflight = {}

    def _native(self, index, timeout):
        args = ["python3", "-c", _READ, self.nonce, index]
        candidate = json.loads(command(self.guest, args, timeout=timeout))
        count = candidate["count"]
        require(count is None or (type(count) is int and count >= 0), "invalid count")
        require(type(candidate["original"]) is bool, "invalid identity")
        for key in ("focus", "initial", "changed"):
            require(type(candidate[key]) is bool or candidate[key] is None, "invalid observation")
        return candidate

    def _sample(self, expected, timeout):
        if timeout <= 0:
            return None, {}
        deadline = time.monotonic() + timeout

        def read(reader, *args):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                result = reader(*args, timeout=remaining)
            except Exception:
                return None
            return result if time.monotonic() <= deadline else None

        current = {}
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            # A socket timeout is per operation. Never overlap requests to the same
            # endpoint or consume a late reply from an earlier observation.
            for key, reader, args in (
                ("color", _pixels, (self.guest, expected)),
                ("state", self._native, (str(int(self._replacement)),)),
            ):
                prior = self._inflight.get(key)
                if prior is None or prior.done():
                    current[key] = self._inflight[key] = pool.submit(read, reader, *args)
            done, _ = wait(current.values(), timeout=max(0, deadline - time.monotonic()))
            results = {key: task.result() for key, task in current.items() if task in done}
            return results.get("color"), results.get("state") or {}
        finally:
            # Joining a stalled reader here would make the other channel late too.
            pool.shutdown(wait=False, cancel_futures=True)

    def _initial(self, timeout):
        color, state = self._sample(_INITIAL, timeout)
        focused = state.get("focus") is True
        original = state.get("original")
        return dict(
            bound=focused and original is True,
            ready=color is True and state.get("initial") is True and focused and original is (not self._replacement),
            clean=state.get("count") == 0,
        )

    def _settle(self):
        deadline = time.monotonic() + 125
        consecutive = 0
        while (remaining := deadline - time.monotonic()) > 0:
            observed = self._initial(min(remaining, 12))
            consecutive = consecutive + 1 if observed["ready"] and observed["clean"] else 0
            if consecutive == 2:
                return
            time.sleep(2)
        raise RuntimeError("GTK pad not ready, no input sent")

    def prepare(self):
        require(not self._prepared, "already prepared")
        command(self.guest, ["python3", "-c", _LAUNCH, self.nonce, self.case, _WINDOW])
        self._settle()
        if self.case == "G05":
            command(self.guest, ["touch", "/tmp/p0-pad-" + self.nonce + "/replace"])
            self._replacement = True
            self._settle()
        self._prepared = True

    def preflight(self):
        require(self._prepared, "pad not prepared")
        return self._initial(10)

    def observe(self, timeout):
        require(self._prepared, "pad not prepared")
        color, state = self._sample(_FINAL, timeout)
        focus = state.get("focus")
        title = state.get("changed")
        if title is False and state.get("initial") is not True:
            title = None
        return dict(
            color=color,
            title=title,
            count=state.get("count"),
            bound=None if focus is None else focus and state["original"],
        )
