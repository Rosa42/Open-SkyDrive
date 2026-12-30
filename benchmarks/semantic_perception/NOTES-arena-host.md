# 英文 Arena 隔离评测场

仅供本机评测进程使用。不要把本目录、游戏文件、浏览器对象、任务编号、场地准备参数、导出日志或控制权交给策略。每次运行使用全新的离线无头 Chromium、一个上下文和一个专用页面。策略只能接收脱敏的公开英文提示词、实时截图及可选的当前进程声音，输出受限的鼠标键盘动作。

## 复现环境

从项目根目录执行。实测 Windows、Python 3.13.13、Playwright 1.66.1、Chromium headless shell 1228、NumPy 2.6.0、OpenCV 5.1.0。界面校验依赖 1280×800、缩放 1、英文和相同字体。换浏览器或字体后，卡片标题或模式无法核验会中止。

~~~powershell
$py = ".\.scratch\arena-edge\.venv\Scripts\python.exe"
& $py -B benchmarks/semantic_perception/stage.py
& $py -B -m unittest discover -s benchmarks/semantic_perception -p test_arena_host.py
~~~

默认检查 .scratch/semantic-host/arena 的 36 项文件，逐字节与 MiG-NJU/MiniSkydive 提交 f64c0325d63e551028caa061f39ce9ee43fbe7ef 的 skydive-arena Git blob 校验。检查只读取哈希所需字节，不解析脚本。需要生成新目录时可额外指定 --install-from 指向已有原版 skydive-arena 本地目录，--root 指向不存在的新目录。它只复制白名单，不联网、不修改旧目录。原版若被 Git 自动转为 CRLF，会校验失败。

该子集包含英文语音包、离线表格、机器人资源及对应许可证。没有下载或打包单独 MP3。实测 E2 前 15 秒识别出语音，尚未核实全部音轨在全部关卡上的完整性。

## 评测方调用

~~~python
import time
from arena_host import ArenaHost

with ArenaHost(root=arena_dir, chrome=chrome_path) as host:
    instruction = host.prepare(task)  # 任务编号只在评测方使用
    # 此时可进入 ArenaAudio(host.browser) 采集专用进程音频
    host.start()  # 评测方代为履行公开提示的单次 Start
    while time.monotonic() < deadline:
        jpeg = host.grab()
        if host.finished:
            metadata = host.save_result(empty_run_folder)
            break
        if host.intermission:
            host.wait(100)
            continue
        # 仅向隔离策略传递 instruction、jpeg 和当前音频
        # 评测方审查动作，通过受限的 host 方法执行
    else:
        raise TimeoutError("missing official settlement")
~~~

每个任务独立创建宿主。默认声音开启，禁音冒烟传 audio=False。英文提示由屏幕上的 Skydive prompt 滚动转录，删去含标题或编号的首句。新建页面默认官方连续集、L1 开始。宿主在大厅点选 AI Agent，校验公开的卡片编号及模式标志后允许启动。仅宿主读取场地截图来校验入口和结算。策略图像遮除顶部标题、可见场次底栏及关间标题，保持输入坐标不变。

可用动作为 click(x, y)、move(x, y)、down()、up()、press(key)、key_down(key)、key_up(key)、type_text(text)。顶栏和识别到的退出底栏不可点击。禁止组合键、Tab 及浏览器导航快捷键。表格以方向键移动。宿主属于受信任的评测层，策略进程的文件和网络隔离需由调用方实现。

结算后 grab() 返回 None，动作停止。save_result(folder) 仅在已创建的空输出位置保存真实结算截图 result.png 和官方按钮导出 result.json。常规五轮用原始 average，并以每轮得分、通过数和有效性复核。旧版十轮用原始 score 作为统一的 average，以 points 总和和 summary.score 复核。结果与原始日志仅限独立对账，严禁反馈策略。识别失败、超时或导出不符均须保留异常状态，不补分。

本轮实测 13 个准备页，11 项启动抓帧，B2 与 E1 仅检查准备页。C1 和 A1 分别以空操作实测五轮和十轮的结算、导出与复算。这些检查只证明场地链路，不是模型成绩。
