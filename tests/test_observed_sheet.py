"""Evidence requirements for an isolated numeric table. No actual input device."""

import asyncio
from types import SimpleNamespace

import pytest
from freefall import cli
from freefall.point.bound import BoundClick, BoundEnter, BoundType
from freefall.types import Frame
from freefall.commands import parse_line
from freefall.safety.gate import Verdict

np = pytest.importorskip("numpy")
cv = pytest.importorskip("cv2")
from freefall.perception.cell_focus import CellFocus  # noqa: E402

BOX = (100, 95, 195, 133)
HEAD = ((16, 95, 95, 133), (100, 50, 195, 91))


def image(active=None, typed=False, other=False):
    im = np.full((170, 310, 3), 248, np.uint8)
    cv.putText(im, "Maps" if not other else "Quiz", (20, 120), 0, 0.6, (10, 10, 10))
    cv.putText(im, "Hits", (108, 79), 0, 0.6, (10, 10, 10))
    if active:
        l, t, r, b = active
        cv.rectangle(im, (l, t), (r, b), (38, 91, 198))
    if typed:
        cv.putText(im, "14", (120, 120), 0, 0.6, (10, 10, 10))
    return im


def test_focus_follows_visible_cell_and_headers_not_a_click_receipt():
    mark = CellFocus(image(), BOX, HEAD)
    assert mark.focused(image(BOX))
    assert not mark.focused(image())
    assert not mark.focused(image((195, 95, 290, 133)))
    assert not mark.focused(image(BOX, other=True))
    assert not mark.focused(image(BOX, typed=True))
    assert not mark.editing(image(BOX))
    assert mark.editing(image(BOX, typed=True))
    assert not mark.editing(image(typed=True))
    assert not mark.editing(image(BOX, typed=True, other=True))


@pytest.mark.parametrize("bad", [(), ((8, 20, 400, 30),), ((8, 20, 24, 25),)])
def test_missing_identity_stops_before_edit(bad):
    with pytest.raises(ValueError):
        CellFocus(image(), BOX, bad)


def test_audio_permission_tied_to_pending_command_and_latest_frame():
    from freefall.point.sheet import Ticket

    f = Frame(b"one", 310, 170, 1, 1)
    next_frame = Frame(b"two", 310, 170, 1.01, 2)
    frames = SimpleNamespace(newest=lambda: f)
    approve = Verdict("confirm", "risk 1.00 >= 0.6", 1, 2, "local")

    def cmd(s):
        return parse_line(s, width=310, height=170)

    for proposal, line in [
        (BoundClick(f, 144, 111), "click 144 111"),
        (BoundType(f, "78"), 'type "78"'),
        (BoundEnter(f), "press enter"),
    ]:
        ticket = Ticket(proposal, frames, lambda: False, 2, 7)
        assert ticket.matches(cmd(line), approve)
        assert not ticket.matches(cmd('type "77"'), approve)
        assert not ticket.matches(cmd(line), Verdict("deny"))
        assert not ticket.matches(cmd(line), Verdict("confirm", "untrusted", 1, 2, "local", force=True))
        assert not ticket.matches(cmd(line), Verdict("confirm", "another message", 1, 2, "local"))
        assert ticket.valid(1.1, 7) and not ticket.valid(1.1, 8)
        assert not ticket.valid(1.151, 7)
        assert not ticket.valid(0.9, 7)
        frames.newest = lambda: next_frame
        assert not ticket.valid(1.05, 7)
        frames.newest = lambda: f


def test_form_cannot_enable_keyboard_on_normal_input_surface(tmp_path):
    panel = SimpleNamespace(isolated_surface=True, isolated_fields=False, check_before_post=None)
    with pytest.raises(PermissionError):
        asyncio.run(
            cli.run_selection_on_surface(
                "Click a cell, type a number and press Enter.",
                panel,
                complete=lambda *_: pytest.fail("model"),
                reader=None,
                selector=None,
                data_dir=tmp_path,
                approved=True,
                max_edits=2,
            )
        )


def test_receipt_requires_new_ink_without_editor_and_matching_headers():
    mark = CellFocus(image(), BOX, HEAD)
    assert mark.after_enter(image(typed=True))
    assert not mark.after_enter(image(BOX, typed=True))
    assert not mark.after_enter(image(typed=True, other=True))
    assert not mark.after_enter(image())


def test_surface_can_revoke_between_gate_and_delivery():
    from freefall.point.sheet import FieldPointer, Ticket

    f = Frame(b"one", 310, 170, 1, 1)
    frames = SimpleNamespace(newest=lambda: f)
    stub = SimpleNamespace(counts={})
    pointer = FieldPointer(
        "", {}, None, None, None, lambda: [], max_clicks=1, max_edits=1, report=stub, permit=lambda op: op == "click"
    )
    pointer.observer = SimpleNamespace(speech=SimpleNamespace(revision=2))
    pointer.clock = SimpleNamespace(now=lambda: 1.04)
    pointer.pending = Ticket(BoundClick(f, 44, 88), frames, lambda: False, 1.06, 2)
    assert pointer.current()
    pointer.pending = Ticket(BoundClick(f, 44, 88), frames, lambda: False, 1.06, 2, "finish")
    assert not pointer.current()
    pointer.permit = lambda op: True
    assert pointer.current()
    pointer.clock = SimpleNamespace(now=lambda: 1.06)
    assert not pointer.current()


def test_later_speech_may_relocate_but_never_retype():
    from freefall.point.sheet import EditLedger

    scope = (("first",), ("copy", "r", "c", "8", 1))
    ledger = EditLedger()
    assert ledger.locate(scope, 5)
    assert not ledger.locate(scope, 5)
    assert ledger.locate(scope, 7)
    ledger.consume(scope)
    assert not ledger.locate(scope, 9)


def test_existing_grid_outline_and_cursor_cannot_supply_evidence():
    mark = CellFocus(image(BOX), BOX, HEAD)
    assert not mark.focused(image(BOX))
    caret = image(BOX)
    caret[105:126, 133] = 0
    assert not mark.editing(caret)


def test_negative_submit_cannot_be_removed_from_request():
    from freefall.perception.fields.field_transfer import extract

    assert not extract("Click a cell, type a number and press Enter. Submit after the call. Do not submit.")


@pytest.mark.parametrize(
    "force, grant, outcome", [(True, True, "deny"), (False, True, "allow"), (False, False, "deny")]
)
def test_fixture_approval_never_claims_a_human_or_overrides_force(force, grant, outcome):
    from freefall.safety.gate import SafetyGate

    gate = SafetyGate(live=True)
    cmd = parse_line("press enter", width=180, height=120)
    seen = []

    async def decide(command, verdict):
        seen.append(command)
        return grant

    gate.fixture_confirm = decide
    v = asyncio.run(
        gate.finalize(cmd, Verdict("confirm", "the focused element is unknown", 0, 1, "local", force=force))
    )
    assert v.action == outcome and not v.confirmed
    assert seen == ([] if force else [cmd])
    assert ("isolated surface policy" in v.reason) == (outcome == "allow")


def test_ocr_cache_keeps_the_original_measurement_and_forces_readback():
    from freefall.point.sheet import SheetReader

    engine = SimpleNamespace(detect=lambda im: [(8, 6, 40, 30)])
    calls = []

    def recognize(images):
        calls.extend(int(i[0, 0, 0]) for i in images)
        return [(str(int(im[0, 0, 0])), 1.0) for im in images]

    engine.recognize = recognize
    reader = SheetReader(engine)
    for n in [10, 20, 30]:
        reader(np.full((60, 70, 3), n, np.uint8))
    reader.fresh(np.full((60, 70, 3), 30, np.uint8))
    assert calls == [10, 30, 30]


@pytest.mark.parametrize("interruption", ["none", "before_type", "before_enter", "deny", "lost_focus"])
def test_product_sheet_control_and_cancellation(monkeypatch, tmp_path, interruption):
    from PIL import Image
    from freefall.capture.capturer import CaptureEnded
    from freefall.point import sheet
    from freefall.types import DisplayGeometry

    class Table:
        name = "test-sheet"
        check_before_post = None
        display = DisplayGeometry(1, 0, 0, 310, 170, 1)
        isolated_surface = isolated_fields = True

        def __init__(self):
            self.started = False
            self.events = []
            self.revoke = False
            self.expired = False

        def start(self):
            self.started = True

        def grab(self, d, max_edge):
            assert self.started
            if self.expired:
                raise CaptureEnded()
            return Image.new("RGB", (310, 170))

        def poll_audio(self):
            if self.revoke:
                self.revoke = False
                return [dict(kind="onset")]
            return []

        def post(self, event):
            if event.kind not in ("mouse_up", "key_up"):
                assert self.check_before_post()
            self.events.append(event.kind)
            if (interruption, event.kind) in (("before_type", "mouse_up"), ("before_enter", "unicode")):
                self.revoke = True
            if event.kind == "key_up":
                self.expired = True

    table = Table()
    receipts = []

    class Observe:
        def __init__(self, *args):
            self.seq = 0
            self.speech = SimpleNamespace(revision=1)
            self.quiet_since = 0
            self.form = SimpleNamespace(
                fingerprint=(("Maps",), ("Hits",)), preview=True, anchors=(("maps", HEAD[0]), ("hits", HEAD[1]))
            )

        def close(self):
            pass

        def observe(self, frame, ms, events, editing):
            self.seq = frame.seq
            if events:
                self.speech.revision += 1
                table.expired = True
            selected = "mouse_up" in table.events and interruption != "lost_focus"
            if interruption == "lost_focus" and table.events:
                table.expired = True
            scene = image(BOX if selected else None, typed="unicode" in table.events)
            item = (
                None
                if editing or table.events
                else dict(
                    row="Maps",
                    column="Hits",
                    kind="assign",
                    token=("assign", "Maps", "Hits", "14", 1),
                    value="14",
                    box=BOX,
                    point=(130, 110),
                )
            )
            return (
                scene,
                dict(
                    ms=ms + 2200,
                    epoch=2,
                    reset=False,
                    objects=[dict(text="Call ended", evidence={"text": {"ms": ms + 2200}})],
                ),
                item,
            )

        def sent(self, *args):
            receipts.append(1)

    monkeypatch.setattr(sheet, "SheetObserver", Observe)
    report = asyncio.run(
        cli.run_selection_on_surface(
            "Click a cell, type a number and press Enter. Submit after the call.",
            table,
            complete=None,
            reader=None,
            selector=None,
            data_dir=tmp_path,
            approved=True,
            max_edits=1,
            max_seconds=4,
            permit_field=lambda kind: interruption != "deny",
        )
    )
    clicks = ["mouse_move", "mouse_down", "mouse_up"]
    expected = {
        "none": clicks + ["unicode", "key_down", "key_up"],
        "deny": [],
        "before_type": clicks,
        "before_enter": clicks + ["unicode"],
        "lost_focus": clicks,
    }
    assert table.events == expected[interruption]
    assert receipts == ([1] if interruption == "none" else [])
    assert table.check_before_post is None and report.status != "done"
    if interruption == "none":
        assert [a["kind"] for a in report.actions] == ["click", "type", "enter"]
        assert report.counts["surface_permissions"] == 3
        assert report.counts["read_back"] == 0


@pytest.mark.parametrize(
    "hints,age,expected",
    [
        (["Meeting ended"], 50, True),
        (["Meeting ended", "Meeting active"], 50, False),
        (["On meeting"], 20, False),
        (["Meeting ended"], 2200, False),
        (["Meeting ended"], -5, False),
        (["Meeting ended", "Meeting ended"], 10, False),
        (["Seminar ended"], 10, False),
    ],
)
def test_visible_endpoint_needs_current_requested_subject(hints, age, expected):
    from freefall.point.sheet import visible_endpoint

    state = dict(
        ms=3100, objects=[dict(text=s, status="tracked", evidence={"text": {"ms": 3100 - age}}) for s in hints]
    )
    assert visible_endpoint("meeting", state) is expected


@pytest.mark.parametrize(
    "text,expected",
    [
        (" 125 ", "125"),
        ("1,250", "1250"),
        ("1,250,800.75", "1250800.75"),
        ("1,25", "1,25"),
        ("1,,250", "1,,250"),
        ("12,350,8", "12,350,8"),
        ("", ""),
    ],
)
def test_do_not_strip_ambiguous_numeric_punctuation(text, expected):
    from freefall.perception.fields.field_recovery import _observed
    from freefall.perception.fields.field_transfer import _numeric

    assert _numeric(text) == expected
    assert _observed({"a": dict(text=text, entry=False)})["a"][0] == expected


def test_readback_conflict_requires_new_samples():
    from freefall.point.sheet import Readback

    proof = Readback()
    assert proof.observe(None, True) is None
    assert proof.observe(False, True) is None
    assert proof.observe(None, True) is None
    assert proof.observe(True, False) is None
    assert proof.observe(None, True) is None
    assert proof.observe(None, None) is None
    assert proof.observe(None, True) is None
    assert proof.observe(None, True) == "crop_twice"
    assert Readback().observe(True, None) == "full"


@pytest.mark.parametrize("value,score,status", [("1,25", 0.98, False), ("125", 0.98, True), ("5", 0.2, None)])
def test_unreadable_cell_is_distinct_from_contradiction(monkeypatch, value, score, status):
    from freefall.perception.fields import field_rescan
    from freefall.point.sheet import SheetReader

    monkeypatch.setattr(field_rescan, "ink_patch", lambda crop: crop)
    reader = SheetReader(None, SimpleNamespace(recognize=lambda _: [(value, score)]))
    assert reader.read_cell(image(), BOX, "125") is status


@pytest.mark.parametrize(
    "kind,ended,quiet,allowed",
    [
        ("copy", False, 3000, False),
        ("copy", False, 4010, True),
        ("copy", True, 1200, False),
        ("copy", True, 2100, True),
        ("finish", False, 20000, False),
        ("finish", True, 2300, True),
        ("finish", True, None, False),
    ],
)
def test_only_submission_requires_an_explicit_end(kind, ended, quiet, allowed):
    from freefall.point.sheet import wait_reason

    assert (wait_reason(kind, True, ended, quiet) is None) is allowed
