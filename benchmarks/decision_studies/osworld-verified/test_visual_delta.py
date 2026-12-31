import pytest
from PIL import Image, ImageDraw

from visual_delta import observe, verdict, field_label


def line(label, x=44, y=14, confidence=0.97):
    return dict(text=label, confidence=confidence, box=[x, y, x+88, y+24])


def canvas(caret=False, highlight=True, second=False):
    img = Image.new("RGB",(440,240),"white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((46,46,306,81), outline="blue" if highlight else "grey", width=2)
    if caret:
        draw.rectangle((59,51,60,74), fill="black")
    if second:
        draw.rectangle((75,51,76,74), fill="black")
    return img


def test_only_new_ink_and_unique_reading_are_evidence_of_an_appearance():
    a = canvas()
    b = a.copy()
    ImageDraw.Draw(b).rectangle((45,110,95,123),fill="black")
    v = observe(b, [line("  Print  ",y=105),line("File")], (a,[line("File")]))
    assert verdict(v,"Print") == "appeared"
    assert verdict(v,"print") == "appeared"
    assert verdict(v,"File") == "preexisting"
    assert verdict(v,"Printer") == "unknown"
    assert verdict(v,"") == "unspecified"
    assert verdict(observe(a,[line("Print")],(a,[])), "Print") == "unknown"
    assert verdict(observe(a,[],(b,[line("Print")])), "Print") == "unknown"
    assert verdict(observe(b,[line("Print",y=105)]*2,(a,[])), "Print") == "ambiguous"
    assert verdict(observe(b,[line("Print",y=105,confidence=0.6)],(a,[])), "Print") == "unknown"
    assert verdict(observe(b,[line("Print",y=105)],None), "Print") == "unknown"


def test_unique_adjacent_label_requires_new_caret_and_frame():
    prior = (canvas(highlight=False), [line("City")])
    for image in [canvas(False),canvas(True,False),canvas(True,True,True)]:
        assert field_label(observe(image,[line("City")],prior)) is None
    active = canvas(True)
    assert field_label(observe(active,[line("City")],prior)) == "City"
    assert field_label(observe(active,[line("City"),line("City",y=150)],prior)) is None
    assert field_label(observe(active,[line("City")],None)) is None
    assert field_label(observe(active,[line("City")],(active,[line("City")]))) is None
    assert field_label(observe(active,[line("City",x=250)],prior)) is None
    assert field_label(observe(active,[line("City")],(prior[0],[]))) is None


@pytest.mark.parametrize("bad", [[line("x",x=-1)], [line("x",confidence=1.1)], [None], "x"])
def test_malformed_frame_rejected(bad):
    with pytest.raises(ValueError):
        observe(canvas(),bad,None)
