"""Local Windows launcher for Freefall with OpenCode Go."""
import asyncio
import io
import os
import sys
import time
from pathlib import Path

MODEL = "deepseek-v4.1-flash"
URL = "https://opencode.ai/zen/go/v1"


def run_log_dir():
    """Keep private transcripts out of the checkout shared by different accounts."""
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return str(base / "Freefall" / "OpenSkyDrive" / "runs")


async def check(key):
    from PIL import Image, ImageDraw, ImageFont
    from freefall.providers.deepseek import DeepSeekProvider
    from freefall.types import Frame, Message

    image = Image.new("RGB", (400, 180), "white")
    ImageDraw.Draw(image).text((60, 45), "73582", font=ImageFont.load_default(size=76), fill="black")
    buf = io.BytesIO()
    image.save(buf, "JPEG")
    provider = DeepSeekProvider(MODEL, key, URL)
    prompt = Message("user", "Read the digits in this image. Reply only with the digits.")
    frame = Frame(buf.getvalue(), *image.size, 0)
    result = "".join([s async for s in provider.stream([prompt], images=[frame], max_tokens=64)])
    print("测试图识别结果", result.strip()[:50])
    return int(result.strip() != "73582")


def main():
    key = os.getenv("OPENCODE_API_KEY", "").strip()
    if not key:
        print("请先设置 OPENCODE_API_KEY，然后重新启动。")
        return 1
    if "--check" in sys.argv:
        return asyncio.run(check(key))
    print("Freefall  |  OpenCode Go  |  DeepSeek V4.1 Flash")
    print("预览模式只建议下一步，不点击。执行模式可以操作鼠标和键盘，按 Esc 停止。")
    print("输入任务后，屏幕截图和指令将通过 OpenCode Go 发给模型。请先隐藏敏感信息。")
    mode = input("回车预览 / 输入 live 执行 / q 退出 > ").strip().lower()
    if mode not in ("", "live"):
        return 0
    task = input("输入任务，留空退出 > ").strip()
    if not task:
        return 0
    os.environ["DEEPSEEK_API_KEY"] = key
    os.environ["FREEFALL_DEEPSEEK_BASE_URL"] = URL
    from freefall.cli import main as run
    args = ["run", "--runs-dir", run_log_dir(), "--provider", "deepseek:" + MODEL, "--text", task]
    args += ["--live", "--max-turns", "6"] if mode else ["--dry-run", "--max-turns", "1", "--no-tap"]
    if not mode:
        print("5 秒后开始预览，请切换到目标窗口。")
        time.sleep(5)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
