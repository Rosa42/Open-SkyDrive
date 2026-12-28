"""Independent R11 acceptance. Real compiler, ledger and temporary files, fake screen and text adapters."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest import TestCase
from unittest.mock import Mock, patch

from composition.engine import CATALOG, Runtime
from composition.planner import compile_graph, parse
from composition.recipes import Store
from composition.recovery import Gate
from screen_control.core import Refused, Result, Window
from test_desktop_loop import RUN, shot

SELECT = parse("将选区概括为一句话，写入新记事本并导出 TXT")
INLINE = parse("将这段文字概括为一句话，导出 TXT。原文：SnippetPrivate11")
TRANSLATE = parse("将这段文字翻译成英语，导出 TXT。原文：SnippetPrivate11")
NAME = "选区摘要"
LABEL = "WaitingPrivate11"


class Fake:
    def __init__(self, index):
        self.window = Window(index, 100 + index, 200 + index, "ClassPrivate11")
        self.select = Mock(return_value=(self.window, "TitlePrivate11", (15, 40), f"SourcePrivate11-{index}"))
        self.transform = Mock(side_effect=lambda text, instruction: "ResultPrivate11-" + text)
        self.open_editor = Mock(return_value=(Window(index + 300, index + 350, index + 400, "Fake"), index))
        self.insert = Mock(return_value=Result("verified", "P0", "OK"))

    def observe_run(self, run, label=LABEL):
        def observe(*args):
            snap = shot(1, replace(RUN, label=label))
            return replace(snap, frame=replace(snap.frame, target=self.window, epoch=run + ".1"))

        self.observe = Mock(side_effect=observe)


def compile_request(req):
    outputs = [i for i, target in ((8, "editor"), (9, "file")) if target in req.scope.outputs]
    return compile_graph(req, {"source": req.scope.source, "steps": list(req.required), "outputs": outputs})


class RecipeAcceptance(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = self.folder / "ledger.db"
        self.path = self.folder / "FilePrivate11.txt"
        self.new = self.folder / "new.txt"
        self.stop = Event()
        self.attach(1)
        # Only fake editor targets. Never acquire the actual desktop-wide mutex.
        self.enterContext(patch("composition.recovery.foreground", new=nullcontext))
        for name in ("local_llama.ensure_server", "local_llama.request", "composition.planner.propose"):
            self.enterContext(patch(name, side_effect=AssertionError("Unexpected planner/model access")))

    def attach(self, index):
        self.io = Fake(index)
        self.rt = Runtime(self.db, self.io)
        self.store = Store(self.rt)

    def preview(self, req=SELECT, name=None, **opts):
        graph = compile_graph(req, self.store.resolve(name, req, **opts)) if name else compile_request(req)
        return self.rt.preview(graph, self.stop, provided=req.provided)

    def finish(self, req=SELECT, path=None, *, wait=False, optional=False):
        preview = self.preview(req)
        if wait:
            self.io.observe_run(preview.run)
        self.rt.deliver(
            preview,
            self.stop,
            path=path or self.path,
            approved=True,
            gate=Gate(self.io.window, LABEL) if wait else None,
            skip_existing=optional,
            timeout=1.5,
        )
        return preview

    def published(self, req=SELECT, **opts):
        first = self.finish(req, **opts)
        key = self.store.record(first, approved=True)
        self.store.publish(key, NAME, approved=True)
        return first

    def replay(self, preview, **opts):
        return self.store.deliver(NAME, preview, self.stop, approved=True, path=self.new, **opts)

    def tamper(self, sql, run):
        with closing(sqlite3.connect(self.db)) as db, db:
            self.assertEqual(db.execute(sql, (run,)).rowcount, 1)

    def test_no_implicit_or_truthy_approval_for_capture_or_publication(self):
        p = self.finish()
        for denied in (False, 1, None):
            with self.subTest(denied=denied), self.assertRaises(Refused):
                self.store.record(p, approved=denied)
        self.assertFalse(self.store.drafts())
        key = self.store.record(p, approved=True)
        self.assertIn(key, self.store.drafts())
        for denied in (False, 1, None):
            with self.subTest(denied=denied), self.assertRaises(Refused):
                self.store.publish(key, NAME, approved=denied)
        self.assertFalse(self.store.search())
        with self.assertRaises(Refused):
            self.store.lookup(NAME)
        with self.assertRaises(Refused):
            self.store.resolve(NAME, SELECT)

    def test_draft_coalesces_different_inputs_and_never_reuses_old_destination(self):
        a = self.finish()
        original = self.path.read_bytes()
        key = self.store.record(a, approved=True)
        self.attach(2)
        b = self.finish(path=self.new)
        self.assertNotEqual(a.text, b.text)
        self.assertEqual(self.store.record(b, approved=True), key)
        self.assertEqual(self.store.drafts(), [key])
        self.assertEqual(self.path.read_bytes(), original)

    def test_preview_canceled_partial_unknown_and_skipped_must_not_train(self):
        p = self.preview()
        with self.assertRaises(Refused):
            self.store.record(p, approved=True)
        with self.assertRaises(Refused):
            self.rt.deliver(p, self.stop, approved=False, path=self.path)
        with self.assertRaises(Refused):
            self.store.record(p, approved=True)
        self.io.insert.return_value = Result("unknown", "P0", "lost confirmation")
        with self.assertRaises(Refused):
            self.rt.deliver(p, self.stop, approved=True, path=self.path)
        with self.assertRaises(Refused):
            self.store.record(p, approved=True)
        self.assertFalse(self.path.exists())
        self.attach(2)
        self.path.write_bytes(b"unchanged")
        skipped = self.finish(optional=True)
        self.assertEqual(self.path.read_bytes(), b"unchanged")
        with self.assertRaises(Refused):
            self.store.record(skipped, approved=True)
        self.assertFalse(self.store.drafts())

    def test_complete_status_is_insufficient_after_mutating_node_or_evidence(self):
        for i, sql in enumerate(
            (
                "UPDATE node SET refs='[]' WHERE run=? AND id='write'",
                "UPDATE node SET state='unknown' WHERE run=? AND id='file'",
                "UPDATE node SET version=999 WHERE run=? AND id='text0'",
                "UPDATE node SET op='text.generate' WHERE run=? AND id='text0'",
                "DELETE FROM node WHERE run=? AND id='page'",
                "UPDATE delivery SET revision=2,changes=1 WHERE run=?",
                "UPDATE delivery SET body='mismatch' WHERE run=?",
                "UPDATE delivery SET status='active' WHERE run=?",
            )
        ):
            with self.subTest(sql=sql):
                p = self.finish(path=self.folder / f"change{i}.txt")
                self.tamper(sql, p.run)
                with self.assertRaises(Refused):
                    self.store.record(p, approved=True)
        self.assertFalse(self.store.drafts())

    def test_forged_text_selection_or_run_cannot_be_recorded(self):
        p = self.finish()
        for forged in (
            replace(p, text="different"),
            replace(p, selection=self.io.select.return_value[:-1] + ("other source",)),
            replace(p, run="a" * 32),
        ):
            with self.subTest(forged=forged), self.assertRaises(Refused):
                self.store.record(forged, approved=True)
        self.assertFalse(self.store.drafts())

    def test_same_op_different_transform_cannot_launder_a_recipe(self):
        p = self.finish(INLINE)
        # Both traces use text.transform with identical refs and text lengths.
        fake = replace(p, graph=compile_request(TRANSLATE))
        with self.assertRaises(Refused):
            self.store.record(fake, approved=True)
        self.assertFalse(self.store.drafts())

    def test_unique_name_and_single_publication(self):
        self.published()
        self.assertFalse(self.store.drafts())
        alt = self.store.record(self.finish(INLINE, self.new), approved=True)
        with self.assertRaises(Refused):
            self.store.publish(alt, NAME, approved=True)
        self.store.publish(alt, "原文摘要", approved=True)
        with self.assertRaises(Refused):
            self.store.publish(alt, "二次发布", approved=True)
        self.assertCountEqual(self.store.search(), (NAME, "原文摘要"))
        self.assertIn(NAME, self.store.search("选区"))

    def test_no_free_text_or_target_metadata_in_recipe(self):
        req = parse("将GoalPrivate11概括为一句话，导出 TXT。原文：SnippetPrivate11")
        self.published(req, wait=True)
        published = repr(self.store.lookup(NAME))
        with closing(sqlite3.connect(self.db)) as db:
            dump = "\n".join(db.iterdump())
        # File-only run has no editor page receipt in the normal runtime ledger.
        for marker in (
            "GoalPrivate11",
            "SnippetPrivate11",
            "ResultPrivate11",
            "FilePrivate11",
            "ClassPrivate11",
            LABEL,
        ):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, dump + published)
                self.assertNotIn(marker.encode(), self.db.read_bytes())

    def test_rebind_fresh_selection_gate_window_editor_and_file(self):
        a = self.published(wait=True, optional=True)
        saved = self.path.read_bytes()
        first_insert = self.io.insert
        self.attach(17)
        fresh = self.preview(name=NAME, wait=True, optional=True)
        self.io.observe_run(fresh.run, "Fresh")
        self.replay(fresh, gate=Gate(self.io.window, "Fresh"), skip_existing=True)
        self.assertNotEqual(a.text, fresh.text)
        self.io.observe.assert_called()
        first_insert.assert_called_once()
        self.io.insert.assert_called_once_with(self.io.open_editor.return_value, fresh.text, self.stop)
        self.assertEqual(saved, self.path.read_bytes())
        self.assertEqual(self.new.read_text(encoding="utf-8"), fresh.text)
        self.assertIn("SourcePrivate11-17", fresh.text)

    def test_inline_new_goal_and_argument_keep_source_and_targets(self):
        self.published(TRANSLATE)
        fresh = parse("翻译成法语，再导出 TXT。原文：another sentence")
        p = self.preview(fresh, NAME)
        self.replay(p)
        self.assertIn("another sentence", self.new.read_text(encoding="utf-8"))
        self.assertIn("法语", self.io.transform.call_args.args[1])
        self.io.select.assert_not_called()
        self.io.insert.assert_not_called()

    def test_no_escalation_or_wrong_argument_binding(self):
        self.published(INLINE)
        self.attach(2)
        for req, opts in (
            (TRANSLATE, {}),
            (parse("将选区概括为一句话，导出 TXT"), {}),
            (parse("概括为一句话，放到记事本，导出 TXT。原文：other"), {}),
            (parse("概括为一句话，只预览。原文：other"), {}),
            (INLINE, {"wait": True}),
            (INLINE, {"optional": True}),
        ):
            with self.subTest(req=req, opts=opts), self.assertRaises(Refused):
                self.store.resolve(NAME, req, **opts)
        self.io.select.assert_not_called()
        self.io.open_editor.assert_not_called()
        self.assertEqual(self.store.stats(NAME)["calls"], 0)

    def test_deliver_rechecks_preview_scope_and_transform_even_if_resolve_bypassed(self):
        self.published(INLINE)
        self.attach(2)
        for req in (TRANSLATE, SELECT):
            p = self.preview(req)
            with self.subTest(req=req), self.assertRaises(Refused):
                self.replay(p)
            self.assertFalse(self.new.exists())
            self.io.open_editor.assert_not_called()

    def test_wait_and_skip_cannot_be_removed_after_resolve(self):
        self.published(wait=True, optional=True)
        self.attach(2)
        p = self.preview(name=NAME, wait=True, optional=True)
        with self.assertRaises(Refused):
            self.replay(p)
        self.io.open_editor.assert_not_called()
        self.assertFalse(self.new.exists())

    def test_gate_cannot_be_substituted_with_a_different_window(self):
        self.published(wait=True)
        previous = self.io.window
        self.attach(2)
        p = self.preview(name=NAME, wait=True)
        with self.assertRaises(Refused):
            self.replay(p, gate=Gate(previous, LABEL))
        self.io.open_editor.assert_not_called()
        self.assertFalse(self.new.exists())

    def test_changed_selection_before_delivery_cannot_write(self):
        self.published()
        self.attach(7)
        p = self.preview(name=NAME)
        self.io.select.return_value = (self.io.window, "different")
        with self.assertRaises(Refused):
            self.replay(p)
        self.io.open_editor.assert_not_called()
        self.assertFalse(self.new.exists())

    def test_drift_after_publish_and_after_resolve_stops_before_writes(self):
        self.published()
        self.attach(8)
        p = self.preview(name=NAME)
        op = "text.transform"
        with patch.dict(CATALOG, {op: replace(CATALOG[op], version=17)}):
            with self.assertRaises(Refused):
                self.store.resolve(NAME, SELECT)
            with self.assertRaises(Refused):
                self.replay(p)
        self.io.open_editor.assert_not_called()
        self.assertFalse(self.new.exists())

    def test_statistics_four_keys_no_preview_cancel_or_duplicate_count(self):
        self.published()
        self.attach(9)
        before = self.store.stats(NAME)
        self.assertEqual(set(before), {"calls", "success_rate", "created", "last_used"})
        self.assertEqual(before["calls"], 0)
        p = self.preview(name=NAME)
        for denied in (False, 1, None):
            with self.subTest(denied=denied), self.assertRaises(Refused):
                self.store.deliver(NAME, p, self.stop, approved=denied, path=self.new)
        self.assertEqual(before, self.store.stats(NAME))
        self.assertFalse(self.new.exists())
        self.replay(p)
        with self.assertRaises(Refused):
            self.replay(p)
        self.attach(10)
        after = self.store.stats(NAME)
        self.assertEqual(after["calls"], 1)
        self.assertEqual(after["success_rate"], 1)
        self.assertEqual(after["created"], before["created"])
        self.assertTrue(after["last_used"])

    def test_partial_readback_failure_counts_once_but_is_not_success(self):
        self.published()
        self.attach(10)
        self.replay(self.preview(name=NAME))
        p = self.preview(name=NAME)
        missing = self.folder / "partial.txt"
        with patch("composition.recovery.create_file", side_effect=OSError("lost readback")):
            with self.assertRaises(Refused):
                self.store.deliver(NAME, p, self.stop, path=missing, approved=True)
        self.assertEqual(self.io.insert.call_count, 2)
        self.assertFalse(missing.exists())
        stats = self.store.stats(NAME)
        self.assertEqual(stats["calls"], 2)
        self.assertAlmostEqual(stats["success_rate"], 0.5)

    def test_skipped_existing_file_counts_as_call_not_success(self):
        self.published(optional=True)
        p = self.preview(name=NAME, optional=True)
        self.new.write_bytes(b"KEEP")
        self.replay(p, skip_existing=True)
        self.assertEqual(self.new.read_bytes(), b"KEEP")
        stats = self.store.stats(NAME)
        self.assertEqual(stats["calls"], 1)
        self.assertEqual(stats["success_rate"], 0)

    def test_simultaneous_confirmations_compete_for_one_run(self):
        self.published(INLINE)
        p = self.preview(INLINE, NAME)
        ready = Barrier(2)

        def deliver(i):
            ready.wait(timeout=3)
            try:
                self.store.deliver(NAME, p, self.stop, path=self.folder / f"once{i}.txt", approved=True)
                return True
            except Refused:
                return False

        with ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(pool.map(deliver, (1, 2)), [True, False])
        self.assertEqual(len(list(self.folder.glob("once*.txt"))), 1)
        stats = self.store.stats(NAME)
        self.assertEqual(stats["calls"], 1)
        self.assertEqual(stats["success_rate"], 1)

    def test_search_caps_results_and_finds_an_older_exact_match(self):
        for i in range(21):
            inputs = ("翻译成英语", "概括", "润色", "提取", "改写")
            req = parse(f"{inputs[i // 5]}，然后{inputs[i % 5]}，导出 TXT。原文：hello")
            key = self.store.record(self.finish(req, self.folder / f"{i}.txt"), approved=True)
            self.store.publish(key, f"技能{i:02d}", approved=True)
        self.assertLessEqual(len(self.store.search()), 20)
        self.assertLessEqual(len(self.store.search("技能")), 20)
        for name in ("技能00", "技能20"):
            self.assertIn(name, self.store.search(name))

    def test_dependency_drift_after_preview_stops_before_any_editor_or_file_write(self):
        self.published()
        self.attach(2)
        p = self.preview(name=NAME)
        self.tamper("UPDATE node SET refs='[]' WHERE run=? AND id='write'", p.run)
        with self.assertRaises(Refused):
            self.replay(p)
        self.assertFalse(self.new.exists(), "old or damaged dependency evidence only detected after writing TXT")
        self.io.open_editor.assert_not_called()
        self.io.insert.assert_not_called()

    def test_completed_run_cannot_be_reinterpreted_as_a_different_branch_or_target(self):
        for i, sql in enumerate(
            (
                "UPDATE delivery SET optional=1 WHERE run=?",
                "UPDATE delivery SET dest=NULL WHERE run=?",
                "UPDATE delivery SET action_id='wrong.write' WHERE run=?",
            )
        ):
            with self.subTest(sql=sql):
                p = self.finish(path=self.folder / f"receipt{i}.txt")
                self.tamper(sql, p.run)
                with self.assertRaises(Refused):
                    self.store.record(p, approved=True)
        self.assertFalse(self.store.drafts())

    def test_draft_corrupted_before_review_or_after_publish_is_rejected(self):
        p = self.finish()
        key = self.store.record(p, approved=True)
        self.tamper("UPDATE recipe SET structure='{}' WHERE key=?", key)
        with self.assertRaises(Refused):
            self.store.publish(key, NAME, approved=True)
        self.assertFalse(self.store.search())
        p = self.finish(INLINE, self.new)
        key = self.store.record(p, approved=True)
        self.store.publish(key, NAME, approved=True)
        self.tamper("UPDATE recipe SET structure='{}' WHERE key=?", key)
        with self.assertRaises(Refused):
            self.store.resolve(NAME, INLINE)

    def test_mutating_resolved_proposal_never_changes_published_skill(self):
        self.published()
        answer = self.store.resolve(NAME, SELECT)
        answer["steps"].append(3)
        answer["outputs"].remove(9)
        expected = self.store.resolve(NAME, SELECT)
        self.assertEqual(expected["steps"], [4])
        self.assertCountEqual(expected["outputs"], [8, 9])

    def test_recording_same_run_cannot_generate_second_unreviewed_copy(self):
        p = self.published()
        with self.assertRaises(Refused):
            self.store.record(p, approved=True)
        self.assertFalse(self.store.drafts())
        self.assertEqual(self.store.search(), [NAME])
