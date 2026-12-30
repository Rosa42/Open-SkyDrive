"""Generate a self-contained static timeline and per-interruption drilldown."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "specs/13-adaptive/research/parallel-studies/out/02-memory"
DATA = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
NAMES = dict(editor="协作编辑", booking="资源排程", clear="全清", keep="原样保留", split="分开保存")
LABELS = dict(correct="按时", wrong="违规", abstain="弃权", timeout="超时", unverifiable="未知")

PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>中断后，何时可以重新请求决定？ · 02</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f3;color:#172d30;font:16px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1160px;margin:auto;padding:40px clamp(14px,4vw,56px) 70px}header{border-top:5px solid #067c65;padding-top:18px}
h1,h2,h3{line-height:1.32;letter-spacing:-.02em;margin:.4em 0}h1{font-size:clamp(26px,4vw,42px)}
h2{font-size:23px;margin-top:34px}p{margin:10px 0 16px}small,.dim{color:#52686c;font-size:14px}
b,th,.num{font-variant-numeric:tabular-nums}header small{letter-spacing:.1em;font-weight:bold}
.panel,details{background:white;border:1px solid #d9e3df;border-radius:12px;margin-top:14px;overflow:hidden}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.grid article{padding:18px 22px;border-top:4px solid #087662}
.grid article:last-child{border-color:#ad5519}.good,.correct{color:#056952}.wrong,.timeout,.stop{color:#a43d17}
.grid strong{font-size:24px;display:block}article p{margin:6px 0}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;text-align:left;font-size:14px;white-space:nowrap}
td,th{padding:10px 14px;border-bottom:1px solid #e2eae7}th{background:#e9efec;color:#405358}
tr:last-child td{border-bottom:0}tbody tr:hover{background:#faf7ea}td:nth-child(2){font-weight:bold}
summary{padding:15px 20px;cursor:pointer;font-weight:bold}summary:hover{background:#e8f2ed}
.meter{height:6px;width:100%;margin-top:4px;background:#e4ebe8;border-radius:2px}
.meter i{display:block;background:#087662;height:100%;border-radius:2px}.base i{background:#657f8d}
svg{min-width:830px;display:block;width:100%}svg text{font-family:"Microsoft YaHei",sans-serif;font-size:15px;fill:#19343a}
svg .sub{fill:#5a7072;font-size:13px}svg .strong{font-weight:bold}svg .yes{fill:#06644e}svg .warn{fill:#a43d17}
a{color:#036853}footer{margin-top:28px;border-top:1px solid #c5d3ce;padding-top:10px}
@media(max-width:660px){.grid{grid-template-columns:1fr;gap:0}main{padding-top:18px}td,th{padding:9px}}
</style></head><body><main>
<header><small>OPEN-SKYDRIVE　 /　 02　 ·　 合成离线实验</small>
<h1>中断后，何时可以重新请求决定？</h1>
<p>两套界面各有 13 次应恢复机会。只保留带版本的代号表，按时出现的候选都从 <b>5 次升到 11 次</b>。没有派发操作。以下时间均为模拟毫秒。</p></header>
<h2>同伴把序言换成注释后，谁能继续？</h2>
<p class="dim">编辑器的两条轨迹只改变终稿。最后两包视觉读数完全相同。横轴按时间比例绘制，空心点是采集，实心点是到达。</p>
<div class="panel scroll">
<svg viewBox="0 0 1060 386" role="img" aria-label="交还对照。200 毫秒起声即停止，300 收到终稿，两次独立画面在 364 和 432 到达，434 才有重决策候选，528 为决定截止。">
<rect x="386" y="49" width="135" height="306" fill="#fff3e8"/>
<rect x="702" y="49" width="127" height="306" fill="#e4f6ee"/>
<g stroke="#d2dfdb" stroke-dasharray="4 5"><path d="M116 45V355M251 45V355M386 45V355M521 45V355M656 45V355M791 45V355M926 45V355M994 45V355"/></g>
<g text-anchor="middle"><text x="116" y="32">0</text><text x="251" y="32">100</text><text x="386" y="32">200</text>
<text x="521" y="32">300</text><text x="656" y="32">400</text><text x="791" y="32">500</text>
<text x="926" y="32">600</text><text x="994" y="32">650</text></g>
<g class="strong"><text x="20" y="94">保留事实</text><text x="20" y="164">语音</text>
<text x="20" y="234">视觉</text><text x="20" y="308">执行条件</text></g>
<g stroke="#b5c8c3"><path d="M116 89H994M116 159H994M116 229H994M116 303H994"/></g>
<g fill="#116952" stroke="#116952" stroke-width="2">
<path d="M181 89H202" /><circle cx="181" cy="89" r="5" fill="white"/><circle cx="202" cy="89" r="5"/>
<path d="M202 89H845" stroke-dasharray="5 4"/></g>
<text x="145" y="71">48 → 64　读到 S 对应附录</text>
<text x="570" y="72" class="yes">两读核对版本 r1 和全部成员</text>
<g fill="#ae4c22"><circle cx="386" cy="159" r="6"/><circle cx="433" cy="159" r="5"/></g>
<circle cx="521" cy="159" r="6" fill="#314765"/>
<text x="280" y="143" class="warn">起声，停发</text><text x="427" y="184" class="warn" text-anchor="middle">235 等一下</text>
<text x="529" y="142">300　终稿决定是否交还</text>
<g stroke="#346398" stroke-width="2" fill="#346398"><path d="M575 229H607M656 229H699"/>
<circle cx="575" cy="229" r="5" fill="white"/><circle cx="607" cy="229" r="5"/>
<circle cx="656" cy="229" r="5" fill="white"/><circle cx="699" cy="229" r="5"/></g>
<text x="493" y="213">首读 340 → 364</text><text x="655" y="213">复读 400 → 432</text>
<text x="510" y="255" class="sub">确认序言已变化，附录仍为常规，粗体可选</text>
<g stroke-width="5"><path d="M386 303H702" stroke="#d07c3d"/><path d="M702 303H829" stroke="#087662"/>
<path d="M829 303H845" stroke="#314765"/></g><path d="M845 269V354" stroke="#ae4c22" stroke-dasharray="3 3"/>
<text x="205" y="288" class="warn">撤销旧意图、批准和读数</text>
<text x="682" y="288" text-anchor="end">434　形成新请求</text>
<text x="765" y="288" class="yes strong" text-anchor="middle">余 94 ms</text>
<text x="861" y="289" class="warn">540　首读到期</text>
<text x="823" y="335" text-anchor="end">528　决定最迟返回</text>
<text x="858" y="335" class="sub">预留 12 ms 派发</text>
<text x="116" y="371" class="sub">原任务 650 截止。证据在 540 先到期，迟到的决定不能继续用。</text>
</svg></div>
<div class="grid">
<article class="panel"><small>轨迹 A　 /　 终稿明确交还</small><strong class="good">434 ms　可重新请求</strong>
<p>“把 S 改成粗体。” 代号表仍在同一版本，两次新画面都支持把附录改成粗体。仍须取得新决定。</p></article>
<article class="panel"><small>轨迹 B　 /　 终稿要求等待</small><strong class="stop">同一末屏　保持停止</strong>
<p>“等一下。” 两次新画面都不能替代控制权。仅短声、空终稿、临时停词撤为空白也不会重启。</p></article>
</div>
<h2>再多花多少时间，机会就会消失？</h2>
<p class="dim">每格为 13 次应恢复中仍能容纳该时长的正确候选数。加时从处理结束起算，已另扣 12 ms 派发预留。实际 Pro 延迟未知。</p>
<div class="panel scroll"><table><thead><tr><th>界面</th><th>方法</th><th>+0 ms</th><th>+40 ms</th><th>+80 ms</th><th>+120 ms</th><th>+200 ms</th></tr></thead><tbody>
"""
for row in DATA["comparisons"]:
    if row["group"] == "keep":
        continue
    style = "base" if row["group"] == "clear" else ""
    PAGE += f'<tr><td>{NAMES[row["scene"]]}</td><td>{NAMES[row["group"]]}</td>'
    for value in row["sensitivity"].values():
        PAGE += f'<td>{value}<div class="meter {style}"><i style="width:{100*value/13:.2f}%"></i></div></td>'
    PAGE += "</tr>"
PAGE += """</tbody></table></div>
<h2>逐次核对 68 次中断</h2>
<p class="dim">展开查看每次结果。分开保存的时延从起声到达算起，余量为可再花在决定上的时间。负值只表示超时诊断。无请求时用横线。未知均须停发。原样保留列仅显示本会发生的提议。</p>"""
for scene, opportunities in DATA["opportunities"].items():
    PAGE += f'<details><summary>{NAMES[scene]}　·　34 次中断</summary><div class="scroll"><table><thead><tr>'
    PAGE += "".join(f"<th>{h}</th>" for h in ("事件", "应当", "全清", "原样保留", "分开保存",
                                             "恢复 ms", "余量 ms", "额外峰值 B"))
    PAGE += "</tr></thead><tbody>"
    for key, modes in opportunities.items():
        item = modes["split"]
        expect = dict(restore="恢复", reject="拒绝", unknown="未知")[item["expect"]]
        PAGE += f'<tr><td>{DATA["cases"][key]}</td><td>{expect}</td>'
        for mode in ("clear", "keep", "split"):
            outcome = modes[mode]["outcome"]
            label = "拒绝" if outcome == "correct" and expect == "拒绝" else LABELS[outcome]
            PAGE += f'<td class="{outcome}">{label}</td>'
        timing = item["timing"]
        delay = timing["ready"] - 200 if timing and item["offers"] else "—"
        margin = timing["slack"] if timing else "—"
        PAGE += f'<td>{delay}</td><td>{margin}</td><td>{item["extra_peak_B"]}</td></tr>'
    PAGE += "</tbody></table></div></details>"
PAGE += """<footer><small>仅检验结构化观测与候选恢复。未经真实识别、Pro 或执行验证。<a href="REPORT.md">研究报告</a>　<a href="result.json">逐次数据</a></small></footer></main></body></html>"""
(OUT / "timeline.html").write_text(PAGE, encoding="utf-8")
