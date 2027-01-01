"""Exercise the real pill callbacks with private test databases and mocked dialogs."""

from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import pill_screen as pill
from screen_control.loop import Step
from screen_control.skills import Library, template
from screen_control.traces import Draft

SCOPE = "example.exe/form"
STEPS = (Step("set", "Entry"), Step("invoke", "Test", expect="Ready"))


@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEFALL_PM_HINTS", raising=False)
    lib = Library(tmp_path / "skills.db")
    skill = lib.publish(SCOPE, "测试流程", STEPS, ("别名",))
    fake = SimpleNamespace(
        busy="",
        dialog=object(),
        library=lib,
        trails=Mock(),
        status=Mock(),
        w=SimpleNamespace(hwnd=13, pid=2),
        record_next=Mock(),
        stop_event=Mock(),
        background=Mock(),
        hide=Mock(),
    )
    fake.record_next.get.return_value = False
    monkeypatch.setattr(pill, "scope_for", lambda _: SCOPE)
    monkeypatch.setattr(pill.gui, "GetWindowText", lambda _: "test")
    monkeypatch.setattr(pill.knowledge, "scope_of", lambda _: SCOPE)
    monkeypatch.setattr(pill.knowledge, "recall", lambda *_: ())
    monkeypatch.setattr(pill.messagebox, "askyesnocancel", Mock(return_value=None))
    monkeypatch.setattr(pill.messagebox, "askyesno", Mock(return_value=False))
    monkeypatch.setattr(pill.simpledialog, "askstring", Mock(return_value="new-value"))
    return fake, skill


def review(fake, steps=STEPS):
    pill.ScreenPanel.review_draft(fake, Draft(1, SCOPE, "临时", 1, steps))
    fake.trails.publish.assert_not_called()
    fake.trails.discard.assert_not_called()
    return pill.messagebox.askyesnocancel.call_args.args[1]


def preview(fake, skill):
    pill.ScreenPanel.authorize(fake, skill=skill)
    assert fake.busy == "" and not fake.background.called and not fake.hide.called
    assert pill.messagebox.askyesno.call_args.kwargs["default"] == "no"
    return pill.messagebox.askyesno.call_args.args[1]


def test_draft_exact_only_and_no_writes(panel):
    fake, skill = panel
    fake.library.publish("other", "其他", STEPS)
    before = fake.library.path.read_bytes()
    text = review(fake, skill.bind(["private-value"]))
    assert "测试流程 v1" in text and "其他" not in text and "private-value" not in text
    assert "测试流程" not in review(fake, tuple(reversed(STEPS)))
    assert "测试流程" not in review(fake, (STEPS[0], Step("invoke", "Test", expect="Done")))
    assert fake.library.path.read_bytes() == before


def test_old_version_no_longer_suggested_and_no_arbitrary_winner(panel):
    fake, _ = panel
    fake.library.publish(SCOPE, "测试流程", (Step("invoke", "New", expect="Ready"),))
    assert "测试流程" not in review(fake)
    for name in ("甲流程", "乙流程"):
        fake.library.publish(SCOPE, name, STEPS)
    text = review(fake)
    assert "多个技能" in text and "甲流程" not in text and "乙流程" not in text


def test_history_is_scoped_and_cancel_never_runs(panel):
    fake, skill = panel
    for i, status in enumerate(["failed", "verified", "unknown", "cancelled", "running"]):
        fake.library.begin(skill, str(i))
        if status != "running":
            fake.library.finish(str(i), status)
    other = fake.library.publish("other", "测试流程", STEPS)
    fake.library.begin(other, "other")
    before = fake.library.path.read_bytes()
    text = preview(fake, skill)
    for label in ("最近 5 次", "已核验 1", "失败 1", "未知 1", "取消 1", "未结束 1"):
        assert label in text
    assert fake.library.path.read_bytes() == before
    new = fake.library.publish(SCOPE, "测试流程", (Step("invoke", "New", expect="Ready"),))
    assert "最近" not in preview(fake, new)


def test_many_unknowns_and_recent_limit(panel):
    fake, skill = panel
    for i in range(18):
        fake.library.begin(skill, str(i))
        fake.library.finish(str(i), "verified" if i < 10 else "unknown")
    text = preview(fake, skill)
    assert "最近 16 次" in text and "未知 8" in text and "重新核验" in text


def test_busy_database_and_disabled_hints(panel, monkeypatch):
    fake, skill = panel
    fake.library.begin(skill, "pending")
    with closing(fake.library.connect()) as db:
        db.execute("BEGIN EXCLUSIVE")
        assert "测试流程" not in review(fake)
        assert "最近" not in preview(fake, skill)
    monkeypatch.setenv("FREEFALL_PM_HINTS", "0")
    assert "测试流程" not in review(fake)
    assert "最近" not in preview(fake, skill)
    assert template(skill.steps) == template(STEPS)


def test_stale_scope_never_shows_previous_draft(panel, monkeypatch):
    fake, _ = panel
    monkeypatch.setattr(pill, "scope_for", lambda _: "other")
    pill.ScreenPanel.review_draft(fake, Draft(1, SCOPE, "临时", 1, STEPS))
    pill.messagebox.askyesnocancel.assert_not_called()
    fake.trails.publish.assert_not_called()
    fake.trails.discard.assert_not_called()


def test_closed_window_during_review(panel, monkeypatch):
    fake, _ = panel
    monkeypatch.setattr(pill, "scope_for", Mock(side_effect=pill.gui.error(6, "OpenProcess", "invalid handle")))
    pill.ScreenPanel.review_draft(fake, Draft(1, SCOPE, "临时", 1, STEPS))
    pill.messagebox.askyesnocancel.assert_not_called()
    fake.status.set.assert_called_once_with("应用已变化，请重新查看轨迹")


def test_approval_keeps_original_execution_and_direct_evidence(panel, monkeypatch):
    fake, skill = panel
    fake.library.begin(skill, "old")
    fake.library.finish("old", "verified")
    monkeypatch.setenv("FREEFALL_REQUIRE_DIRECT_CONTROL", "1")
    monkeypatch.setattr(pill, "control_facts", Mock(return_value=None))
    monkeypatch.setattr(pill, "Controller", Mock())
    monkeypatch.setattr("screen_control.skills.scope_for", lambda _: SCOPE)
    pill.messagebox.askyesno.return_value = True
    fake.journal, fake.dialog, fake.view, fake.epoch = Mock(), Mock(), Mock(), "fixed-epoch"
    pill.ScreenPanel.authorize(fake, skill=skill)
    assert "已核验 1" in pill.messagebox.askyesno.call_args.args[1]
    assert pill.Controller.call_args.kwargs["require_direct"] is True
    control = pill.Controller.return_value
    control.run.assert_not_called()
    fake.dialog.after.call_args.args[1]()
    fake.background.assert_called_once()
    fake.background.call_args.args[1]()
    control.run.assert_called_once()
    steps, view, target, epoch = control.run.call_args.args
    assert steps[0].text == "new-value"
    assert (view, target, epoch) == (fake.view, fake.w, fake.epoch)
    assert fake.library.stats(skill)[:2] == (2, 1.0)
    fake.trails.record.assert_not_called()
