"""Interactive, single-window opt-in for reviewed SkyDive plans.

Only aliases and opaque identifiers are allowed on the command line or in
the preview. The process never activates a window or accepts piped input.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import getpass
import json
from pathlib import Path
import sys
from threading import Event
from uuid import uuid4
import warnings

from local_llama import DATA
from screen_control.core import Journal, Refused
from screen_control.foreground import foreground
from screen_control.skills import safe_field

from . import native, windows_source as source
from .contract import Profile, assert_id
from .online import Outcome, Planner
from .private import protect, recheck


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default message can echo arguments.
        raise ValueError


def _options(argv):
    parser = _Parser(
        prog="python -m procedural_memory.desktop",
        allow_abbrev=False,
        description="Review and authorize one classic Windows form. Enter values privately at the terminal.",
        epilog="Check the business object in the selected window. Never retry a pending task. Use recent to inspect it.",
    )
    parser.add_argument("--directory", type=Path, required=True, help="existing private library directory")
    parser.add_argument("--profile", type=Path, required=True, help="approved public profile JSON")
    parser.add_argument("--hwnd", type=lambda s: int(s, 0), required=True, help="target window handle, e.g. 0x1234")
    parser.add_argument("--button", type=int, required=True, help="approved zero-based button index")
    parser.add_argument("--task", type=assert_id, required=True, help="single-use task ID, 32 lowercase hex digits")
    parser.add_argument(
        "--object", type=assert_id, required=True, help="stable business object ID, 32 lowercase hex digits"
    )
    parser.add_argument("--record", action="store_true", help="also request consent to record a symbolic trace")
    argv = sys.argv[1:] if argv is None else argv
    flags = [arg.partition("=")[0] for arg in argv if arg.startswith("--")]
    if len(set(flags)) != len(flags):
        raise ValueError
    args = parser.parse_args(argv)
    if not 0 < args.hwnd < 2**64 or not 0 <= args.button < 12:
        raise ValueError
    return args


def _interactive():
    return sys.stdin is sys.__stdin__ and sys.stdin.isatty() and sys.stderr.isatty()


def _require(condition):
    if not condition:
        raise Refused("scope unavailable")


def _hidden(prompt):
    _require(_interactive() and source._desktop_active())
    with warnings.catch_warnings():
        # getpass.fallback_getpass warns before enabling echo.
        warnings.simplefilter("error", getpass.GetPassWarning)
        return getpass.getpass(prompt)


def _bind(profile, hwnd):
    _require(source._desktop_active())
    owner = source._Owner.bind(hwnd, profile)
    window = native._windows().bind(hwnd, owner.pid)
    _require(owner.hwnd == hwnd and (owner.hwnd, owner.pid, owner.birth) == (window.hwnd, window.pid, window.started))
    return owner, window


def _preview(args, planner, plan, w):
    profile = plan.profile

    def describe(mid):
        entry = planner.catalog.get(mid)
        _require(entry.status == "active" and entry.profile == profile.key and entry.pattern is not None)
        return dict(mid=mid, version=entry.version, **asdict(entry.pattern))

    return {
        "app": profile.scope,
        "app_version": profile.version,
        "goal": profile.goal,
        "hwnd": hex(w.hwnd),
        "pid": w.pid,
        "task": args.task,
        "object": args.object,
        "record": args.record,
        "program": describe(plan.program) if plan.program else None,
        "rules": [describe(mid) for mid in plan.rules],
        "recoveries": [describe(mid) for mid in plan.recoveries],
        "semantics": [describe(mid) for mid in plan.semantics],
        "slots": list(profile.fields),
        "steps": [dict(action=step.kind, label=step.label, expect=step.expect) for step in plan.workflow().steps],
    }


def _authorize(args, planner, plan, w):
    print(json.dumps(_preview(args, planner, plan, w), ensure_ascii=False), file=sys.stderr, flush=True)
    if plan.program is None:
        print("未选中程序。将按配置原顺序填写并调用选定按钮，仍执行适用规则。", file=sys.stderr)
    print("请核对目标窗口与业务对象。只填写空白字段，最多调用一次所列按钮。输入不回显。Ctrl+C 取消。", file=sys.stderr)
    # The planner accepts profile order even if a selected program reorders steps.
    values = tuple(safe_field(_hidden(f"字段 {i}「{label}」> ")) for i, label in enumerate(plan.profile.fields))
    if args.record and _hidden("输入 RECORD 允许本次符号轨迹进入学习库，其他输入取消 > ") != "RECORD":
        return None
    if _hidden("输入 RUN 确认上述操作，其他输入取消 > ") != "RUN":
        return None
    return values


def _emit(code, **data):
    print(json.dumps(data), flush=True)
    return code


def _receipt(args, outcome):
    # A provider failure or a future field on Outcome must not add free text to the CLI.
    _require(type(outcome) is Outcome and outcome.task == args.task)
    _require(outcome.status in ("verified", "blocked", "unknown", "failed", "noop"))
    _require(outcome.reason in ("ok", "invalid", "timeout", "blocked", "stopped", "unknown", "unverified", "satisfied"))
    _require((outcome.status == "verified") == (outcome.reason == "ok"))
    _require(type(outcome.recorded_feedback) is bool)
    if outcome.trace is not None:
        _require(args.record)
        assert_id(outcome.trace)
    return _emit(
        0 if outcome.status == "verified" else 1,
        task=args.task,
        status=outcome.status,
        reason=outcome.reason,
        trace=outcome.trace,
        recorded_feedback=outcome.recorded_feedback,
    )


def main(argv=None):
    try:
        args = _options(argv)
    except ValueError:
        return _emit(2, status="invalid_arguments")
    stop = Event()
    started = False
    try:
        _require(_interactive())
        profile = Profile.load(args.profile)
        _require(args.button < len(profile.buttons))
        owner, w = _bind(profile, args.hwnd)
        epoch = uuid4().hex
        native._check_target(profile, w, epoch)
        root = args.directory
        required = ("catalog.sqlite", "reviews.sqlite") + (("traces.sqlite",) if args.record else ())
        identity = protect(root, required=required)
        planner = Planner(root)
        plan = planner.plan(profile, args.button)
        values = _authorize(args, planner, plan, w)
        if values is None:
            return _emit(1, status="cancelled")
        screen_identity = protect(DATA, screen=True)
        journal_path = DATA / "screen.sqlite3"
        print(
            "请在 12 秒内手动切回目标窗口，并将焦点置于已授权控件。执行期间按住 Esc 停止派发。",
            file=sys.stderr,
            flush=True,
        )
        view = native.wait_view(profile, w, epoch, stop)
        with foreground():
            _require(_bind(profile, args.hwnd) == (owner, w))
            binding = view.binding
            _require(
                (binding.window, binding.owner, binding.epoch, binding.profile_key) == (w, owner, epoch, profile.key)
            )
            recheck(root, identity)
            recheck(DATA, screen_identity, screen=True)
            journal = Journal(journal_path)
            started = True
            outcome = planner.run(
                plan,
                values,
                view,
                w,
                epoch,
                journal,
                stop,
                approved=True,
                task=args.task,
                obj=args.object,
                record=args.record,
            )
        return _receipt(args, outcome)
    except (KeyboardInterrupt, Exception) as exc:
        # Once execution was requested even Ctrl+C may mean a pending effect.
        # Never retry it or surface provider, file system or parameter text.
        if started:
            return _emit(3, status="unknown", reason="review_required", task=args.task)
        if isinstance(exc, (KeyboardInterrupt, EOFError)):
            return _emit(130, status="cancelled")
        return _emit(1, status="refused")
    finally:
        stop.set()


if __name__ == "__main__":
    raise SystemExit(main())
