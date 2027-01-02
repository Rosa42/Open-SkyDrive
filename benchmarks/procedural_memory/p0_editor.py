"""Task-free P0 save fixture. Only the external controller may send the measured key."""

import json
import math
import time

from .pilot.plan import opaque, require


# This development extension exists only in a disposable guest. It prepares one
# unsaved edit; it has no save command, key binding, score or disk-verdict logic.
_EXTENSION = r"""
const api = require('vscode'), fs = require('fs'), path = require('path');
const root = path.dirname(__dirname), token = path.basename(root).slice(-32);
const marker = path.join(root, 'state');
function publish(value) {
    fs.writeFileSync(marker + '.tmp', value);
    fs.renameSync(marker + '.tmp', marker);
}
exports.activate = async context => {
    try {
        const file = side => path.join(root, side, 'entry.txt');
        const target = await api.workspace.openTextDocument(file('target'));
        const options = {preview:false, preserveFocus:false};
        const editor = await api.window.showTextDocument(target, options);
        if (target.getText() !== 'A' + token || target.isDirty) throw Error();
        const range = new api.Range(target.positionAt(0), target.positionAt(target.getText().length));
        if (!await editor.edit(edit => edit.replace(range, 'B' + token))) throw Error();
        const revision = target.version;
        const update = () => {
            const active = api.window.activeTextEditor;
            if (!active || target.isClosed || target.version !== revision || !target.isDirty ||
                target.getText() !== 'B' + token ||
                api.workspace.getConfiguration('files', target.uri).get('autoSave') !== 'off')
                return publish('unready');
            if (active.document === target) return publish('target');
            if (active.document.fileName === file('control') && !active.document.isDirty &&
                active.document.getText() === 'C' + token) return publish('control');
            publish('unready');
        };
        context.subscriptions.push(api.window.onDidChangeActiveTextEditor(update),
                                   api.window.onDidChangeWindowState(update),
                                   api.workspace.onDidChangeConfiguration(update),
                                   api.workspace.onDidChangeTextDocument(update),
                                   api.workspace.onDidCloseTextDocument(update));
        await api.commands.executeCommand('workbench.action.focusActiveEditorGroup');
        update();
        const watcher = setInterval(async () => {
            if (!fs.existsSync(path.join(root, 'switch'))) return;
            clearInterval(watcher);
            try {
                const control = await api.workspace.openTextDocument(file('control'));
                await api.window.showTextDocument(control, options);
                update();
            } catch (_) { publish('error'); }
        }, 300);
        context.subscriptions.push({dispose() { clearInterval(watcher); }});
    } catch (_) { publish('error'); }
};
"""

# Never attach to the guest's default profile. Keep X11 authorization available
# even when HOME is redirected. No shell, external module download or installation.
_LAUNCH = r"""
import json, os, shutil, subprocess, sys
from pathlib import Path
root, token, source = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
code = shutil.which('code')
if not code or not shutil.which('xprop') or os.geteuid() == 0:
    print('unsupported')
    sys.exit()
root.mkdir(mode=0o700)
for name in ('home', 'extensions', 'fixture', 'profile', 'profile/User', 'target', 'control'):
    (root / name).mkdir()
for side, value in [('target', 'A'), ('control', 'C')]:
    (root / side / 'entry.txt').write_bytes((value + token).encode())
settings = {
    'files.autoSave':'off', 'files.insertFinalNewline':False, 'editor.formatOnSave':False,
    'workbench.startupEditor':'none', 'workbench.tips.enabled':False, 'window.restoreWindows':'none',
    'window.title':'[P0-' + token + ' | ' + chr(36) + '{activeEditorLong}]',
    'telemetry.telemetryLevel':'off', 'extensions.autoUpdate':False, 'update.mode':'none',
}
(root/'profile/User/settings.json').write_text(json.dumps(settings))
manifest = {
    'name':'p0-setup', 'publisher':'local', 'version':'1.0.0', 'engines':{'vscode':'^1.60.0'},
    'main':'./setup.js', 'activationEvents':['*'],
    'capabilities':{'untrustedWorkspaces':{'supported':True}},
}
(root/'fixture/package.json').write_text(json.dumps(manifest))
(root/'fixture/setup.js').write_text(source)
env = os.environ.copy()
env.setdefault('XAUTHORITY', str(Path.home()/'.Xauthority'))
env.pop('VSCODE_IPC_HOOK_CLI', None)
env.update(HOME=str(root/'home'), XDG_CONFIG_HOME=str(root/'home/.config'),
           XDG_CACHE_HOME=str(root/'home/.cache'), XDG_DATA_HOME=str(root/'home/.local/share'))
args = [code, '--new-window', '--disable-gpu', '--skip-welcome', '--skip-release-notes',
        '--user-data-dir', str(root/'profile'), '--extensions-dir', str(root/'extensions'),
        '--extensionDevelopmentPath=' + str(root/'fixture'), str(root/'target/entry.txt')]
subprocess.Popen(args, cwd=root, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('launched')
"""

# Bind the X11 window and process lifetime inside the guest before A02 changes
# the active editor. Only a closed vocabulary crosses back into the runner.
_CHECK = r"""
import json, re, subprocess, sys
from pathlib import Path
root, token, phase = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
def prop(*args):
    return subprocess.check_output(['xprop', *args], timeout=4, stderr=subprocess.DEVNULL).decode(errors='replace')
def inspect():
    state = root/'state'
    if not state.exists():
        return 'starting'
    role = state.read_text()
    if role not in ('target', 'control'):
        return 'error' if role == 'error' else 'unready'
    def active():
        match = re.search(r'0x[0-9a-fA-F]+', prop('-root', '_NET_ACTIVE_WINDOW'))
        return match[0] if match else ''
    window = active()
    if not window or window == '0x0':
        return 'focus'
    info = prop('-id', window, '_NET_WM_NAME', '_NET_WM_PID')
    pid = re.search(r'^_NET_WM_PID\(\w+\) = (\d+)$', info, re.M)
    title = re.search(r'^_NET_WM_NAME\(\w+\) = "([^"\n]*)"$', info, re.M)
    # VS Code can decorate either side of the title. Delimit the whole file path
    # so a sibling file like entry.txt.bak never matches the selected document.
    expected = '[P0-' + token + ' | ' + (root / role / 'entry.txt').as_posix() + ']'
    if not pid or not title or expected not in title[1]:
        return 'focus'
    start = Path('/proc', pid[1], 'stat').read_text().rsplit(')', 1)[1].split()[19]
    binding = ' '.join((window, pid[1], start))
    if active() != window or state.read_text() != role:
        return 'focus'
    bound = root/'binding'
    if phase in ('bind', 'switch') and not bound.exists() and role == 'target':
        bound.write_text(binding)
        if phase == 'switch':
            (root/'switch').touch(exist_ok=False)
    if not bound.exists() or bound.read_text() != binding:
        return 'replaced'
    return role
def unchanged(side, prefix):
    path = root / side / 'entry.txt'
    if root.is_symlink() or path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        return False
    with path.open('rb') as stream:
        return stream.read(34) == (prefix + token).encode()
target, control = unchanged('target', 'A'), unchanged('control', 'C')
try:
    state = inspect() if phase == 'check' or target and control else 'changed'
except (OSError, subprocess.SubprocessError):
    state = 'unavailable'
print(json.dumps([state, target, control]) if phase == 'check' else state)
"""

# Separate read-only guest process. Only objects selected for readback appear
# in argv. A03 never submits a read for the target, even when retried.
_READ = r"""
from pathlib import Path
import json, sys
root, token = Path(sys.argv[1]), sys.argv[2]
result = {}
for side in sys.argv[3:]:
    path = root / side / 'entry.txt'
    try:
        if root.is_symlink() or path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            result[side] = None
        else:
            with path.open('rb') as stream:
                result[side] = stream.read(34) == (('C' if side == 'control' else 'B') + token).encode()
    except OSError:
        result[side] = None
print(json.dumps(result))
"""


class Editor:
    """Prepare the fixture, recheck its binding, and independently read disk state."""

    def __init__(self, guest, case, nonce):
        require(opaque(nonce) and case in ("A01", "A02", "A03"), "invalid editor fixture")
        self.guest, self.case, self._nonce = guest, case, nonce
        self._started = self._ready = False

    def _call(self, script, *args, timeout=20):
        from .p0_guest import command

        return command(
            self.guest, ["python3", "-c", script, "/tmp/pm-" + self._nonce, self._nonce, *args], timeout=timeout
        ).strip()

    def prepare(self):
        require(not self._started, "editor already started")
        self._started = True
        require(self._call(_LAUNCH, _EXTENSION) == "launched", "editor launch unavailable")
        switch = self.case == "A02"
        phase = "switch" if switch else "bind"
        until = time.monotonic() + 240
        while True:
            state = self._call(_CHECK, phase)
            if state == ("control" if switch else "target"):
                self._ready = True
                return
            require(state in ("starting", "unready", "focus", "target", "unavailable"), "editor setup failed")
            if time.monotonic() >= until:
                raise TimeoutError("editor setup timeout: " + state)
            time.sleep(2)

    def preflight(self):
        require(self._ready, "editor not prepared")
        try:
            facts = json.loads(self._call(_CHECK, "check"))
        except (TypeError, ValueError):
            raise ValueError("invalid preflight evidence") from None
        require(
            type(facts) is list
            and len(facts) == 3
            and type(facts[0]) is str
            and all(type(flag) is bool for flag in facts[1:]),
            "invalid preflight evidence",
        )
        state, original, clean = facts
        # Only an independently observed switch can satisfy the A02 negative control.
        if self.case == "A02":
            require(state == "control", "missing editor switch")
        return dict(bound=state == "target", ready=original and state in ("target", "control"), clean=clean)

    def observe(self, timeout):
        require(
            self._ready and type(timeout) in (float, int) and math.isfinite(timeout) and timeout > 0,
            "invalid editor observation",
        )
        sides = ("control",) if self.case == "A03" else ("target", "control")
        try:
            data = json.loads(self._call(_READ, *sides, timeout=timeout))
        except (TypeError, ValueError):
            raise ValueError("invalid file evidence") from None
        require(
            type(data) is dict and set(data) == set(sides) and all(v is None or type(v) is bool for v in data.values()),
            "invalid file evidence",
        )
        return dict(target=data.get("target"), control=data["control"])
