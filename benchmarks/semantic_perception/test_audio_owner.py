from types import SimpleNamespace
import pytest

if __package__:
    from .arena_audio import _launched_browser
else:
    from arena_audio import _launched_browser


def proc(path, pid, *children):
    return SimpleNamespace(exe=lambda: str(path), pid=pid, children=lambda: list(children))


def test_must_be_a_unique_local_driver_with_a_unique_correct_executable(tmp_path):
    driver = (tmp_path / "driver" / "node.exe").resolve()
    exe = (tmp_path / "app" / "chrome-headless-shell.exe").resolve()
    owned = proc(exe, 31)
    node = proc(driver, 5, owned)
    other = proc(tmp_path / "unrelated" / "node.exe", 7, proc(exe, 33))
    assert _launched_browser(proc("python", 1, node, other), driver, exe) == 31
    for children in [
        (other,),
        (node, node),
        (proc(driver, 7, owned, owned),),
        (proc(driver, 7),),
        (proc(driver, 7, proc(tmp_path / "chrome.exe", 10)),),
    ]:
        with pytest.raises(ValueError):
            _launched_browser(proc("python", 1, *children), driver, exe)
