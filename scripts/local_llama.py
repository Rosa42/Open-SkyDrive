"""Project-local llama.cpp Windows/Vulkan runtime. No model hub or cloud fallback."""
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]
EXE = BASE / ".tools" / "llama-cpp" / "llama-server.exe"
MODEL = BASE / ".tools" / "models" / "Qwen3.8-4B-Q4_K_M.gguf"
ALIAS = "open-skydrive-qwen4b"
HOST, PORT = "127.0.0.1", 18084
DATA = Path(os.environ["LOCALAPPDATA"]) / "Freefall" / "OpenSkyDrive" / "local"
KEY = DATA / "server.key"
LOG = DATA / "server.log"
PID = DATA / "server.pid"


class LocalError(RuntimeError):
    pass


def prepare():
    if str(BASE / "src") not in sys.path:
        sys.path.insert(0, str(BASE / "src"))
    from freefall.private_dir import ensure_private_dir
    ensure_private_dir(DATA, "Freefall local settings")
    try:
        with KEY.open("x", encoding="ascii") as out:
            out.write(secrets.token_urlsafe(32) + "\n")
    except FileExistsError:
        pass


def request(path, body=None, timeout=3):
    # Direct loopback, never forward a prompt or key via proxies or redirects.
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        key = KEY.read_text(encoding="ascii").strip()
        if len(key) < 32:
            raise LocalError("本地服务密钥损坏，请检查 server.key。")
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf8")
        conn.request("GET" if body is None else "POST", path, data, headers)
        response = conn.getresponse()
        if response.status == 503:
            raise BlockingIOError("loading")
        if response.status != 200:
            raise LocalError(f"本地推理服务返回 HTTP {response.status}，请检查服务和端口。")
        return json.loads(response.read(1_048_576))
    finally:
        conn.close()


def online():
    try:
        ids = [item.get("id") for item in request("/v1/models").get("data", [])]
        if ALIAS not in ids:
            raise LocalError(f"端口 {PORT} 已被其他模型占用，未发送任务。")
        return True
    except ConnectionRefusedError:
        return False


def server_options(port, key_file):
    """Keep production and explicitly isolated local launchers on identical model settings."""
    args = [str(EXE), "-m", str(MODEL), "--alias", ALIAS, "--host", HOST, "--port", str(port),
            "-c", "4096", "-np", "1", "-ngl", "all", "--device", "Vulkan0",
            "--no-ui", "--no-agent", "--no-slots", "--reasoning", "off",
            "--api-key-file", str(key_file), "--cors-origins", f"http://{HOST}:{port}",
            "--sleep-idle-seconds", "600", "--log-colors", "off"]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LLAMA_ARG_", "GGML_")) and not k.endswith(("_KEY", "_TOKEN", "_SECRET"))}
    return args, env


def ensure_server():
    prepare()
    process = None
    try:
        if online():
            return
    except (BlockingIOError, socket.timeout):
        pass
    else:
        if not EXE.is_file() or not MODEL.is_file():
            raise LocalError("缺少 llama.cpp 或 Qwen GGUF 文件，请检查项目 .tools 目录。")
        args, env = server_options(PORT, KEY)
        with LOG.open("wb") as sink:
            process = subprocess.Popen(args, cwd=EXE.parent, env=env, stdin=subprocess.DEVNULL,
                                       stdout=sink, stderr=sink, creationflags=subprocess.CREATE_NO_WINDOW)
    deadline = time.monotonic() + 100
    while time.monotonic() < deadline:
        time.sleep(0.3)
        try:
            if online():
                if process and process.poll() is None:
                    PID.write_text(str(process.pid), encoding="ascii")
                return
        except (BlockingIOError, socket.timeout):
            continue
        if process and process.poll() is not None:
            raise LocalError("llama.cpp 启动失败，请查看本机 local/server.log。")
    raise LocalError("模型加载超时，请查看本机 local/server.log。")


def stop():
    # Stop only the recorded process if its actual image matches this installation.
    import win32api
    import win32process
    if not PID.exists():
        return False
    pid = int(PID.read_text(encoding="ascii"))
    try:
        process = win32api.OpenProcess(0x0411, False, pid)
    except win32api.error:
        return False
    try:
        if not EXE.samefile(win32process.GetModuleFileNameEx(process, 0)):
            raise LocalError("进程不匹配，未停止其他程序。")
        win32api.TerminateProcess(process, 0)
        PID.unlink(missing_ok=True)
        return True
    finally:
        process.Close()


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["stop"]:
            print("服务已停止" if stop() else "没有正在运行的本项目服务")
        else:
            ensure_server()
            print(f"{ALIAS} ready http://{HOST}:{PORT}/v1")
    except Exception as exc:
        print(type(exc).__name__, str(exc))
        sys.exit(1)
