"""Adversarial restart tests. Temporary storage only, no user windows or model calls."""

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase

from composition.engine import Graph, Node, Runtime, Scope
from composition.recovery import pending, resume
from screen_control.core import Journal, Refused, Request, Result, Window


class PowerLoss(BaseException):
    """Simulate a crash without running ordinary exception handlers."""


BODY = "acceptance09私密草稿，蓝色风筝。"
GOAL = "acceptance09私密任务，写一句话"
PLAN = Graph(
    Scope("original", frozenset({"editor", "file"})),
    (
        Node("archive", "file.create_text", ("manuscript",)),
        Node("manuscript", "text.generate", instruction=GOAL),
        Node("post", "editor.insert", ("sheet", "manuscript")),
        Node("sheet", "editor.open_new"),
    ),
    "manuscript",
)


class Adapter:
    """Keep the simulated external side effects separate from the runtime's own ledger."""

    def __init__(self, root):
        self.journal_path = root / "journal.db"
        self.created = self.opened = self.calls = 0
        self.writes = []
        self.current = self.cut = None
        self.entered, self.release = Event(), Event()

    def create(self, instruction):
        self.created += 1
        return BODY

    def open_editor(self, stop):
        self.opened += 1
        self.current = (Window(42, 71, 300 + self.opened, "Notepad"), 600 + self.opened)
        if self.cut == "before":
            stop.set()
        return self.current

    def inspect_page(self, page):
        return "empty" if page == self.current and all(w != page for w, _ in self.writes) else "changed"

    def insert(self, page, text, stop):
        self.calls += 1
        if self.cut == "hold":
            self.entered.set()
            if not self.release.wait(8):
                raise AssertionError("second executor blocked the test")
        db = Journal(self.journal_path)
        req = Request(page[0], "type", text=text, action_id=self.action)
        db.claim(req, "P0")
        if self.cut == "claim":
            raise PowerLoss
        self.writes.append((page, text))
        if self.cut == "pending":
            raise PowerLoss
        status = self.cut if self.cut in {"sent", "unknown"} else "verified"
        if not db.finish(self.action, status, 0):
            raise AssertionError("receipt missing")
        if self.cut in {"verified", "sent", "unknown"}:
            raise PowerLoss
        return Result(status, "P0", "fixture")


class RecoveryAcceptance(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.dest = root / "acceptance09私密路径.txt"
        self.db = root / "progress.db"
        self.io = Adapter(root)
        self.start = Runtime(self.db, self.io)
        self.preview = self.start.preview(PLAN, Event())
        self.run = self.preview.run
        self.io.action = f"{self.run}.post"

    def reopen(self):
        return Runtime(self.db, self.io)

    def ticket(self):
        matches = [p for p in pending(self.reopen()) if p.run == self.run]
        self.assertEqual(len(matches), 1)
        return matches[0]

    def interrupt(self, cut):
        self.io.cut = cut
        with self.assertRaises(Refused if cut == "before" else PowerLoss):
            self.start.deliver(self.preview, Event(), approved=True, path=self.dest)
        self.io.cut = None
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.io.created, 1)
        self.assertEqual(self.io.opened, 1)
        return self.ticket()

    def recover(self, ticket, **kw):
        options = dict(text=BODY, path=self.dest, approved=True)
        options.update(kw)
        return resume(self.reopen(), ticket, Event(), **options)

    def assert_finished(self, states, path):
        self.assertEqual({n.id: "verified" for n in PLAN.nodes}, states)
        self.assertEqual(path.read_text(encoding="utf8"), BODY)
        self.assertEqual(self.io.created, 1)
        self.assertEqual(len(self.io.writes), 1)
        self.assertEqual(self.io.writes[0][1], BODY)
        self.assertEqual(self.io.calls, 1)
        self.assertNotIn(self.run, [p.run for p in pending(self.reopen())])
        for item in self.db.parent.glob("*.db*"):
            for value in (BODY, GOAL, self.dest.name):
                self.assertNotIn(value.encode(), item.read_bytes())

    def test_no_recovery_authority_from_preview(self):
        self.assertNotIn(self.run, [p.run for p in pending(self.reopen())])
        with self.assertRaises(Refused):
            self.reopen().deliver(self.preview, Event(), approved=True, path=self.dest)
        self.assertEqual(self.io.opened, 0)
        self.assertFalse(self.dest.exists())

    def test_before_write_requires_exact_missing_inputs_then_continues(self):
        ticket = self.interrupt("before")
        other = self.dest.with_name("other.txt")
        for opts in (
            dict(text=None),
            dict(text=""),
            dict(text=BODY + "!"),
            dict(approved=False),
            dict(approved=1),
            dict(path=None),
            dict(path=other),
        ):
            with self.subTest(keys=list(opts)), self.assertRaises(Refused):
                self.recover(self.ticket(), **opts)
            self.assertEqual(self.io.calls, 0)
            self.assertFalse(self.dest.exists() or other.exists())
        self.assert_finished(self.recover(self.ticket()), self.dest)
        self.assertEqual(self.io.opened, 1)
        with self.assertRaises(Refused):
            self.recover(ticket, retarget=True, path=other)
        self.assertFalse(other.exists())

    def test_reused_hwnd_and_changed_child_stop_until_explicit_new_page(self):
        self.interrupt("before")
        w, child = self.io.current
        for changed in [(replace(w, started=w.started + 1), child), (w, child + 1)]:
            self.io.current = changed
            with self.assertRaises(Refused):
                self.recover(self.ticket())
            self.assertEqual((self.io.opened, self.io.calls), (1, 0))
        self.assert_finished(self.recover(self.ticket(), rebind=True), self.dest)
        self.assertEqual(self.io.opened, 2)
        self.assertEqual(self.io.writes[0][0], self.io.current)

    def test_rebinding_interrupt_invalidates_old_plan(self):
        old = self.interrupt("before")
        self.io.current = None
        self.io.cut = "before"
        with self.assertRaises(Refused):
            self.recover(old, rebind=True)
        self.io.cut = None
        self.assertEqual(self.io.opened, 2)
        current = self.ticket()
        self.assertGreater(current.revision, old.revision)
        with self.assertRaises(Refused):
            self.recover(old)
        self.assertEqual(self.io.calls, 0)
        self.assert_finished(self.recover(self.ticket()), self.dest)

    def test_verified_journal_before_progress_commit_skips_the_editor(self):
        ticket = self.interrupt("verified")
        self.io.current = None
        self.assert_finished(self.recover(ticket), self.dest)
        self.assertEqual(self.io.opened, 1)

    def test_only_remaining_file_can_be_explicitly_retargeted(self):
        self.interrupt("verified")
        self.dest.write_text("prior", encoding="utf8")
        new = self.dest.with_name("new-file.txt")
        with self.assertRaises(Refused):
            self.recover(self.ticket(), path=new)
        self.assert_finished(self.recover(self.ticket(), path=new, retarget=True), new)
        self.assertEqual(self.dest.read_text(encoding="utf8"), "prior")
        self.assertEqual(self.io.opened, 1)

    def test_wrong_process_receipt_cannot_skip_a_step(self):
        ticket = self.interrupt("before")
        w = replace(self.io.current[0], started=1111)
        db = Journal(self.io.journal_path)
        db.claim(Request(w, "type", text=BODY, action_id=self.io.action), "P0")
        self.assertTrue(db.finish(self.io.action, "verified", 0))
        with self.assertRaises(Refused):
            self.recover(ticket)
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.io.calls, 0)

    def assert_not_replayed(self, cut, *, review=False):
        self.interrupt(cut)
        if review:
            self.assertTrue(Journal(self.io.journal_path).reviewed(self.io.current[0], self.io.action))
        other = self.dest.with_name("unapproved.txt")
        for opts in ({}, dict(rebind=True), dict(path=other, retarget=True)):
            with self.subTest(opts=tuple(opts)), self.assertRaises(Refused):
                self.recover(self.ticket(), **opts)
            self.assertFalse(self.dest.exists() or other.exists())
            self.assertEqual(self.io.opened, 1)
            self.assertEqual(self.io.calls, 1)
            self.assertEqual(len(self.io.writes), int(cut != "claim"))

    def test_unsettled_claim(self):
        self.assert_not_replayed("claim")

    def test_unsettled_write(self):
        self.assert_not_replayed("pending")

    def test_sent_is_not_verified(self):
        self.assert_not_replayed("sent")

    def test_unknown_is_not_verified(self):
        self.assert_not_replayed("unknown")

    def test_reviewed_is_not_verified(self):
        self.assert_not_replayed("pending", review=True)

    def test_two_recovery_attempts_are_serialized_before_adapter(self):
        ticket = self.interrupt("before")
        self.io.cut = "hold"
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(self.recover, ticket)
            try:
                self.assertTrue(self.io.entered.wait(3))
                second = pool.submit(self.recover, ticket)
                wait((second,), timeout=0.5)
                self.assertEqual(self.io.calls, 1)
            finally:
                self.io.release.set()
            self.assert_finished(first.result(timeout=3), self.dest)
            with self.assertRaises(Refused):
                second.result(timeout=3)
            self.assertEqual(self.io.calls, 1)
