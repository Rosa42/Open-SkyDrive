from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import referent
else:
    import referent

PLAN = dict(
    entity="folder", marker="sticker", relation="which folder contains a sticker", selection="Choose the folder"
)
TEXT = "Remember which folder contains a sticker. Track its motion. Choose the folder after the signal."


def test_request_must_be_grounded_and_affirmative():
    with patch.object(referent, "_complete", return_value=__import__("json").dumps(PLAN)):
        assert referent.extract_referent(TEXT) == PLAN
        assert not referent.extract_referent(TEXT.replace("Choose", "Never choose"))
        assert not referent.extract_referent(TEXT.replace("sticker", "paper"))
        assert not referent.extract_referent("Click the folder.")
    assert not referent.parse(dict(PLAN, entity="sticker"), TEXT)


def state(seq, text=""):
    return dict(ms=seq * 120, seq=seq, epoch=0, objects=[dict(text=text, evidence={"text": {"ms": seq * 120}})])


def test_motion_and_selection_cue_required():
    track = dict(
        target=7,
        relation=dict(id=7, seq=1),
        reason="observed",
        tracks=[{}, {}],
        confidence=0.9,
        box=[1, 2, 20, 30],
        moving=False,
        stable_ms=400,
    )
    ref = referent.Reference(PLAN, lambda **kw: None)
    ref.tracker = SimpleNamespace(update=lambda *_: track, end_selection=lambda: None)
    assert not ref.observe(None, state(1))
    assert not ref.observe(None, state(2, "Choose a folder"))
    track["relation"] = dict(id=7, seq=4)
    assert not ref.observe(None, state(3))
    track["relation"] = dict(id=7, seq=5)
    track["moving"] = True
    assert not ref.observe(None, state(5))
    assert not ref.observe(None, state(6))
    assert not ref.observe(None, state(7, "Select a folder"))
    track["moving"] = False
    assert not ref.observe(None, state(8, "Do not choose a folder"))
    track["relation"] = dict(id=7, seq=9)
    track["moving"] = True
    assert not ref.observe(None, state(9))
    assert not ref.observe(None, state(10))
    track["moving"] = False
    assert not ref.observe(None, state(11, "3 folders"))
    track["reason"] = "unresolved"
    assert not ref.observe(None, state(12, "Click a folder"))
    track["reason"] = "observed"
    current = ref.observe(None, state(13, "Click a folder"))
    assert current["box"] == track["box"]
    ref.consumed = current["token"]
    assert not ref.observe(None, state(14, "Click a folder"))


def test_expired_ocr_is_not_an_instruction():
    packet = state(1, "Select a folder")
    assert referent.cue(packet, "folder")
    assert not referent.cue(packet, "sticker")
    packet["ms"] += 2000
    assert not referent.cue(packet, "folder")


def test_feedback_under_old_prompt_is_retired_before_tracking_the_next_cycle():
    ref = referent.Reference(PLAN, lambda **kw: None)
    calls = []
    track = dict(
        target=1, relation=dict(id=1, seq=1), reason="observed", tracks=[{}, {}],
        confidence=0.9, box=[1, 2, 20, 30], moving=True, stable_ms=0,
    )

    def observe(_, ms, epoch, seq, regions):
        calls.append(seq)
        return track

    def retire():
        calls.append("retire")
        track.update(relation=None, target=None, box=None, reason="unmarked")

    ref.tracker = SimpleNamespace(update=observe, end_selection=retire)
    assert not ref.observe(None, state(1, "Choose a folder"))
    assert not ref.observe(None, state(2, "Choose a folder"))
    assert not ref.observe(None, state(3))
    assert calls == [1, 2, "retire", 3]
    assert not ref.armed and not ref.seen
    assert not ref.observe(None, state(4, "Choose a folder"))
