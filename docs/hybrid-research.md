# Windows 药丸的端云协同模式

当前开发分支为 `develop`。从仓库根目录启动 `Freefall-Pill.cmd`。旧进程只会唤起原来的窗口，代码更新后需要先在药丸中退出再启动。

## 使用

1. 在现有 Windows 虚拟环境中安装可选依赖。已安装主程序时可以运行 `uv pip install --python .venv/Scripts/python.exe XlsxWriter==3.2.9 comtypes==1.5.1`。新环境可选择 pyproject.toml 中的 research 依赖组。
2. 通过当前用户环境变量 `OPENCODE_API_KEY` 提供 OpenCode Go 凭据。不要将凭据写进项目文件或命令参数。
3. 选药丸左上角的「端云协同」。默认仍为本机模式，另有原来的「云端桌面」模式，后者会向模型发送屏幕。
4. 输入「帮我百度一下有哪些openskydive的开源插件，调研汇总一个EXCEL表单给我」。预览只做本地解析。点击执行，核对关键词及联网范围后确认一次。保持百度标签页在前台数秒以便读取。
5. 完成后点「报告」打开目录。报告在 `%LOCALAPPDATA%\Freefall\OpenSkyDrive\reports`，日志在同级 `diagnostics`，只记阶段、耗时、计数与错误类型，不记录原文、网页和密钥。

## 当前能力

- 普通网站、指南和应用任务沿用本机快捷指令与 Qwen 4B。此版本只把明确的百度开源插件、扩展、技能和 MCP 调研加 Excel 导出交给新增流程。项目名须为英文、数字、点、下划线或连字符组成的标识。暂不支持任意网站和任意多步指令。
- 本机从指令解析项目名，直接用默认浏览器打开百度。并行调用 DeepSeek V4.1 Flash 选择补充检索词，并请求公开 GitHub 仓库元数据。浏览器免确认设置不适用于调研。模型无法指定网址或执行命令。
- UIA 只从当前与查询地址匹配的百度文档提取最多两条相关 GitHub 仓库名。无法读取时只用 GitHub，报告和界面标明降级。不会自动填验证码、模拟键鼠或上传截图。
- GitHub 查询无需登录。取最多 14 个匹配仓库的公开 README 和可选插件说明，最多向模型发 10 份文档摘录。仅纳入许可证可辨识的仓库。接口限流、网络和文档结构会影响覆盖面。
- DeepSeek 输出的分类和摘要须关联到本机已有的证据行。链接和许可证来自实际检索，摘要仍需人工复核。程序以字符串格式写入外部文本，校验后保存独立工作簿。停止后不会撤回已发出的请求或关闭已打开的标签页。
- 本分支从 main 创建，包含复合搜索修复。独立的 Codex 状态感知与图标学习留在 `feat/local-state-observer`。

## 命令行复测

要离线检查调研流程的取消、证据与 Excel 内容，或复测工单中断恢复，见[长程任务与离线回归](long-task-review.md)。这些用例不会调用模型或操作桌面。

在仓库根目录使用 PowerShell，去掉最后一行的 `--execute` 即为离线预览。执行会消耗 OpenCode Go 套餐额度。

```powershell
$OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "src;scripts"
.venv\Scripts\python.exe -m unittest discover -s scripts -p "test_*.py"
"百度搜索 OpenSkydive 开源插件，汇总成 Excel" | .venv\Scripts\python.exe scripts\pill_research.py --execute
```
