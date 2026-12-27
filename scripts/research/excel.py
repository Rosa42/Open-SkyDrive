"""Generate a new report in memory. Only trusted source addresses become hyperlinks."""

from datetime import datetime
import io
import uuid
from xml.etree import ElementTree
from zipfile import ZipFile

from local_llama import DATA, LocalError

REPORTS = DATA.parent / "reports"


def render(request, docs, rows, search_url, status, term):
    try:
        import xlsxwriter
    except ImportError:
        raise LocalError("请先安装调研依赖 XlsxWriter，见端云协同说明。") from None

    output = io.BytesIO()
    with xlsxwriter.Workbook(
        output, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False}
    ) as book:

        def style(**opts):
            return book.add_format(
                dict(font_name="Microsoft YaHei", font_size=10, valign="vcenter", text_wrap=True, **opts)
            )

        title = style(bold=True, font_color="#163748")
        header = style(bold=True, font_color="#FFFFFF", bg_color="#096A5C")
        stripes = [style(font_color="#18374D", bg_color=color) for color in ("#F0F6F9", "#FFFFFF")]
        link = style(font_color="#0C609D", underline=True)
        report = book.add_worksheet("调研清单")
        notes = book.add_worksheet("检索记录")
        for sheet, widths in [(report, [17, 28, 24, 42, 32, 16, 16, 55]), (notes, [20, 83])]:
            sheet.hide_gridlines(2)
            for i, width in enumerate(widths):
                sheet.set_column(i, i, width)
        report.merge_range("A1:H1", f"{request.query}  ·  公开项目调研", title)
        report.set_row(0, 29)
        report.merge_range(
            "A2:H2",
            "分类与说明由 DeepSeek 整理，证据摘自公开仓库。请在安装前查阅原文，未进行实机兼容性测试。",
            stripes[0],
        )
        report.set_row(1, 24)
        report.write_row(
            2, 0, ["分类", "名称", "宿主", "功能与接入", "项目仓库", "仓库许可", "文档", "证据摘录"], header
        )
        report.set_row(2, 25)
        report.freeze_panes(3, 1)
        report.autofilter(2, 0, 2 + len(rows), 7)
        for n, item in enumerate(rows, 3):
            doc = docs[item.doc]
            report.set_row(n, 114)
            for j, val in enumerate([item.kind, item.name, item.host, item.summary, doc.repo, doc.license]):
                report.write_string(n, j, val, stripes[n % 2])
            report.write_url(n, 6, doc.url, link, "查看原文")
            report.write_string(n, 7, doc.lines[item.line], stripes[n % 2])
        notes.write_row(0, 0, ["检索范围", "执行情况"], header)
        for n, pair in enumerate(
            [
                ("生成时间", datetime.now().astimezone().isoformat(timespec="seconds")),
                ("关键词", request.query),
                ("百度结果", status),
                ("GitHub 检索", f"项目名 {request.project}，补充词 {term}。仅查有明确许可证的匹配仓库，结果非穷举。"),
                ("证据范围", f"获得 {len(docs)} 份相关文档。未涵盖未公开、未索引或本次无法读取的来源。"),
                ("模型", "OpenCode Go · DeepSeek。未将桌面截图或私人文件作为输入。"),
            ],
            1,
        ):
            notes.write_row(n, 0, pair, stripes[n % 2])
            notes.set_row(n, 39)
        notes.write_string(7, 0, "百度搜索", title)
        notes.write_url(7, 1, search_url, link, "使用相同关键词再次检索")
    with ZipFile(output) as saved:
        sheet = ElementTree.fromstring(saved.read("xl/worksheets/sheet1.xml"))
        if (
            saved.testzip()
            or len(sheet.findall(".//{*}row")) != len(rows) + 3
            or len(sheet.findall(".//{*}hyperlink")) != len(rows)
            or sheet.find(".//{*}f") is not None
        ):
            raise LocalError("工作簿校验未通过，未保存。")
    return output.getvalue()


def publish(content, stopped):
    from freefall.private_dir import ensure_private_dir

    ensure_private_dir(REPORTS, "Freefall reports")
    name = datetime.now().strftime("Research-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    target = REPORTS / (name + ".xlsx")
    temp = target.with_suffix(".tmp")
    try:
        with temp.open("xb") as file:
            file.write(content)
        if stopped.is_set():
            raise LocalError("已停止，未保存。")
        temp.rename(target)
    finally:
        temp.unlink(missing_ok=True)
    return target
