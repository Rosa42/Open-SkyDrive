"""Positive control in a fresh, task-free Ubuntu guest. Only the synthetic pad is clickable."""

from io import BytesIO
import json
import time
from urllib.request import ProxyHandler, Request, build_opener

from .pilot.plan import require

# Fixed guest-only launch. The D0 probe must also work in a standalone develop checkout.
START = (
    "import subprocess,sys; subprocess.Popen([sys.executable,'-c',sys.argv[1]],"
    "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)"
)

# The pad paints a known color before and after the single click, even on a desktop without decorations.
WINDOW = """
import gi
gi.require_version('Gtk', '3.0')
from gi.repository import Gtk, GdkPixbuf, Gdk
win = Gtk.Window(title='SkyProbe')
win.set_position(Gtk.WindowPosition.CENTER)
win.set_default_size(960, 640)
image = Gtk.Image()
box = Gtk.EventBox()
box.add(image)
box.add_events(Gdk.EventMask.BUTTON_PRESS_MASK)
def paint(color):
    tile = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 640, 400)
    tile.fill(color)
    image.set_from_pixbuf(tile)
def clicked(box, event):
    if event.button == 1:
        paint(0x34CD62FF)
        win.set_title('SkyReceipt')
paint(0x5841CEFF)
box.connect('button-press-event', clicked)
win.add(box)
win.fullscreen()
win.show_all()
win.present()
Gtk.main()
"""


def command(guest, args, *, lookup=False):
    require(guest.proc.poll() is None, "no guest")
    data = json.dumps(dict(command=args, shell=False)).encode()
    req = Request(
        f"http://127.0.0.1:{guest.forwards[0]}/execute", data=data, headers={"Content-Type": "application/json"}
    )
    with build_opener(ProxyHandler({})).open(req, timeout=25) as reply:
        result = json.load(reply)
    if lookup and result["returncode"] == 1:
        return ""
    require(result["returncode"] == 0, "fixture command failed")
    return result["output"].strip()


def visible(guest, name):
    require(name in ("SkyProbe", "SkyReceipt"), "unknown title")
    return "IsViewable" in command(guest, ["xwininfo", "-name", name], lookup=True)


def pad(png, expected):
    from PIL import Image

    with Image.open(BytesIO(png)) as img:
        return all(
            max(abs(a - b) for a, b in zip(img.getpixel((x, y)), expected, strict=True)) < 12
            for x in (880, 1040)
            for y in (480, 600)
        )


def trial(guest, adapter, env, actions, record, digest, start):
    command(guest, ["python3", "-c", start, WINDOW])
    until = time.monotonic() + 125
    while time.monotonic() < until:
        png = adapter._png(env._get_obs())
        if pad(png, (88, 65, 206)) and visible(guest, "SkyProbe"):
            break
        time.sleep(2)
    else:
        raise RuntimeError("no visible pad, no input sent")
    before, after = [], []
    for seq, action in enumerate(actions, 1):
        if action["action"] == "wait":
            time.sleep(2)
        before.append(digest(png))
        png, done = adapter._recorded_step(env, adapter.action_for_guest(action), action["action"], seq, png, record)
        after.append(digest(png))
        require(done == (seq == len(actions)), "unexpected termination")
    # Always read the title independently, including when the pixel expectation fails.
    color = pad(png, (52, 205, 98))
    title = visible(guest, "SkyReceipt")
    return (
        dict(
            id="gtk-pad", status="fixture", steps=len(actions), truncated=False, reward=None, color=color, title=title
        ),
        before,
        after,
    )
