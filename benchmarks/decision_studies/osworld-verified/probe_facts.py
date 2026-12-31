"""Local controlled drawings only. No desktop access or action dispatcher."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from screen_facts import owl, read, summarize


def example(dark, state):
    paper, panel, ink, accent, soft = (("#17191e","#30343d","white","#65adff","#48515d") if dark
                                       else ("#f5f6fa","white","#21293a","#126de0","#dceafe"))
    image = Image.new("RGB", (1920,1080), paper)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("arial.ttf", 27 if dark else 30)
    x, y = (840, 310) if dark else (110, 148)
    labels = ("Region", "Owner") if dark else ("Subject","Location")

    def rect(a, b, w, h, color=panel, border=None, width=1):
        draw.rectangle((a,b,a+w,b+h), fill=color, outline=border, width=width)

    def write(a, b, text):
        draw.text((a,b), text, font=font, fill=ink)

    rect(0,0,1920,75)
    write(30,19,"File      Edit      View      Help")
    write(x,y,"New project")
    field = ""
    for i, name in enumerate(labels):
        top = y+90+i*138
        write(x,top,name)
        focus = state == "input"+str(i)
        rect(x,top+39,638,61,soft if state == "hover" and not i else panel,
             accent if focus else "#929ba7", 3 if focus else 1)
        if focus:
            rect(x+16,top+51,2,35,ink)
            field = name

    rect(x,y+390,224,61,soft if state in ("button","menu") else panel,"#929ba7")
    write(x+15,y+401,"More options")
    heading = ""
    if state == "menu":
        heading = "Export" if dark else "Duplicate"
        rect(x,y+452,360,182,panel,"#929ba7",2)
        for i, text in enumerate([heading,"Rename","Archive"]):
            write(x+18,y+465+55*i,text)
    if state == "dialog":
        heading = "Version history" if dark else "Project settings"
        rect(600,310,778,390,panel,"#929ba7",3)
        rect(604,314,770,68,soft)
        write(637,330,heading)
        write(1306,330,"X")
        write(637,438,"Keep a local copy of this project?")
        rect(1024,596,269,62,soft,"#929ba7")
        write(1050,610,"Keep a copy")
    return image, dict(field=field, surface=state if heading else "unknown", heading=heading)


def run(ask):
    seen, rows, times = {}, [], []
    for dark in (False, True):
        for state in ("idle","input0","input1","hover","button","menu","dialog","hidden0","hidden1"):
            image, expected = example(dark, state)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest not in seen:
                start = perf_counter()
                result = read(ask, image)
                times.append(round(1000*(perf_counter()-start), 2))
                seen[digest] = result
            rows.append(dict(dark=dark, state=state, **expected, result=seen[digest], digest=digest))
    unique = list({row["digest"]: row for row in rows}.values())
    return dict(distinct=len(seen), scores=summarize(unique), median_ms=median(times), ms=times, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError("new output required")
    with owl.private(args.model) as ask:
        report = run(ask)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["distinct"], report["scores"], report["median_ms"])
