"""Only an ordinary full second receipt can count as a first observation."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

if __package__:
    from . import field_transfer as ft
    from .speech_context import SpeechContext
    from .test_field_recovery import _whole
else:
    import field_transfer as ft
    from speech_context import SpeechContext
    from test_field_recovery import _whole


def scene(seq, *, sample=None, fault=""):
    state, fields, grid, image = _whole(seq, sample=sample)
    image = np.pad(image, ((0, 0), (0, 240), (0, 0)))
    state.update(width=image.shape[1], phase="baseline" if seq == 2 else "quiet", expires_ms=10**15)
    for cell in grid["cells"]:
        cell.setdefault("entry", False)
    for (row, col), cell in fields.items():
        x, y, r, b = cell["box"]
        cell.update(row_label=row, column_label=col, center=[(x + r) // 2, (y + b) // 2])
    stamp = state["objects"][0]["evidence"]["text"]
    for i, (text, l, t) in enumerate(
        [
            ("Size", 450, 10),
            ("Oak", 350, 45),
            ("8", 450, 45),
            ("Fir", 350, 80),
            ("27", 450, 80),
            ("Ash", 350, 115),
            ("56", 450, 115),
        ]
    ):
        state["objects"].append(
            dict(id=101 + i, text=text, box=[l, t, l + 46, t + 20], status="observed", evidence=dict(text=stamp.copy()))
        )
    source = next(o for o in state["objects"] if o["text"] == "27")
    destination = fields["Fir", "Size"]
    if fault == "source_box":
        source["box"][0] -= 1
    if fault == "source_owner":
        source["id"] += 1000
    if fault == "source_track":
        source["status"] = "moved"
    if fault == "source_epoch":
        source["evidence"]["text"]["epoch"] = state["epoch"] + 1
    if fault == "source_conflict":
        state["objects"].append(dict(source, id=170, text="41"))
    if fault == "source_duplicate":
        state["objects"].append(dict(source, id=171))
    if fault == "source_value":
        source["text"] = "28"
    if fault == "source_pixel":
        x, y = source["box"][:2]
        image[y + 1, x + 1, 1] ^= 1
    if fault == "target_ink":
        destination["ink"] = True
    if fault == "target_shift":
        destination["box"][0] += 1
    if fault == "target_point":
        destination["center"][0] -= 1
    if fault == "table_pixel":
        image[0, 0, 1] ^= 1
    if fault == "grid_clock":
        grid["source"]["seq"] -= 1
    if fault == "time_gap":
        state["ms"] += 151
        grid["source"]["ms"] = state["ms"]
    if fault == "expired":
        state["expires_ms"] = state["ms"] - 1
    return state, fields, grid, image


class Study:
    def __init__(self, first=""):
        self.speech = SpeechContext()
        self.speech.update([dict(kind="final", utterance_id=1, revision=1, text="Copy size", t0_ms=5, end_ms=50)])
        self.events = []
        self.form = ft.Transfer(
            "Use the supplied form.", dict(sums=False, finish=None), lambda **e: self.events.append(e)
        )
        form = self.form
        rows, cols = ["Oak", "Fir", "Ash"], ["Size", "Price"]
        form.audio_generation = 0
        form.fingerprint = tuple(rows), tuple(cols)
        form.handled.add(1)
        form._update(dict(copy=["Size"]), self.speech.current, rows, cols)
        state, fields, grid, image = scene(1)
        offer = form._match(fields, rows, cols, ft.outside(state["objects"], grid["box"]))
        assert offer["row"] == "Oak" and offer["value"] == "8"
        form.preview = ft.expectation(state, self.speech, fields, offer, grid=grid, image=image)
        form.receipt(offer)
        self.offer = offer
        assert self.step(2) is None
        assert self.step(3, fault=first) is None
        assert form.early_copy["row"] == "Fir"
        assert form.early_copy["value"] == ("28" if first == "source_value" else "27")
        assert form.recovery and not form.verified and not form.preview

    def step(self, seq, **kwargs):
        state, _, grid, image = scene(seq, **kwargs)
        with patch.object(ft, "analyze_table", return_value=grid):
            return self.form.observe(image, state, self.speech, None)


def test_first_observation_of_next_copy_is_direct_verified_frame_only():
    s = Study()
    assert s.step(4) is None
    assert s.offer["token"] in s.form.verified and not s.form.recovery and not s.form.preview
    assert not s.form.early_copy and s.form.sent == {s.offer["token"]}
    offer = s.step(5)
    assert offer and offer["row"] == "Fir" and offer["value"] == "27"
    assert s.form.preview and s.form.preview.seq == 5
    assert s.form.sent == {s.offer["token"]} and not s.form.dispatched


@pytest.mark.parametrize(
    "fault",
    [
        "source_box",
        "source_owner",
        "source_epoch",
        "source_track",
        "source_conflict",
        "source_duplicate",
        "source_value",
        "source_pixel",
        "target_ink",
        "target_shift",
        "target_point",
        "table_pixel",
        "grid_clock",
        "time_gap",
        "expired",
        "revision",
        "stream",
        "new_onset",
        "silence",
        "version",
        "commit",
        "unresolved",
        "expectation",
        "wallclock",
        "older_sample",
        "skipped",
        "instructions",
        "plan",
    ],
)
def test_fast_path_is_single_use_and_refuses_unconfirmed_inputs(fault):
    s = Study()
    assert s.step(4) is None and s.form.verified
    if fault == "revision":
        s.speech.revision += 1
    if fault == "stream":
        s.speech = SpeechContext()
        s.speech.update([dict(kind="final", utterance_id=1, revision=1, text="Copy size", t0_ms=5, end_ms=50)])
    if fault in ("new_onset", "silence"):
        kind = "onset" if fault == "new_onset" else "final"
        s.speech.update([dict(kind=kind, utterance_id=2, revision=1, text="", t0_ms=720, end_ms=745)])
    if fault == "version":
        s.form.version += 1
    if fault == "commit":
        s.form.committed = True
    if fault == "unresolved":
        s.form.unresolved = True
    if fault == "instructions":
        s.form.instructions += " Pause."
    if fault == "plan":
        s.form.plan["sums"] = True
    if fault == "expectation":
        with patch.object(ft, "expectation", return_value=None):
            assert not s.step(5)
    elif fault == "wallclock":
        with patch.object(ft.copy_observation, "perf_counter", return_value=2 * 10**12):
            assert not s.step(5)
    else:
        assert (
            s.step(6 if fault == "skipped" else 5, sample=3 if fault == "older_sample" else None, fault=fault) is None
        )
    assert s.form._copy_first is None and s.form.sent == {s.offer["token"]}
    assert not s.form.preview and not s.form.dispatched
    assert not any(e["event"] == "field_copy_observed" for e in s.events)


def test_first_provisional_request_must_match_actual_copy():
    s = Study(first="source_value")
    assert s.step(4) is None and s.form.verified and s.form._copy_first is None
    assert s.step(5) is None
    assert s.step(6)["value"] == "27"


def test_repeated_first_readback_does_not_count():
    s = Study()
    assert s.step(4, sample=3) is None
    assert s.form.recovery and not s.form.verified and not s.form._copy_first
    assert s.step(5) is None and s.form.verified
    assert s.step(6)["value"] == "27"


@pytest.mark.parametrize(
    "fault", ["delivery", "reprojection", "ordinary_mismatch", "untimed", "older_revision", "assignment"]
)
def test_only_the_ordinary_complete_receipt_can_supply_a_view(fault):
    s = Study()
    proof = s.form.recovery
    if fault == "delivery":
        state, fields, grid, image = scene(4)
        proof.table.delivered = lambda *args: (state, grid, fields)
    if fault == "reprojection":
        s.form._projection = SimpleNamespace(closed=False, check=lambda *args, **kwargs: "verified")
    if fault == "ordinary_mismatch":
        # An unrelated missing index may be sufficient for the old edit,
        # but the adjacent copy requires a direct complete signature.
        proof.signature = proof.signature[:-1]
        proof.check = lambda *args, **kwargs: "verified"
    if fault == "older_revision":
        s.speech.revision += 1
    if fault == "assignment":
        s.form.targets[("Fir", "Size")] = ("assign", s.speech.current, "27")
    assert s.step(4, fault="expired" if fault == "untimed" else "") is None
    assert s.form.verified and not s.form.recovery and not s.form._copy_first
    assert s.step(5) is None


def test_previous_proposal_not_reused_with_a_projected_new_ocr_batch():
    s = Study()
    assert s.step(4) is None and s.form._copy_first
    assert s.step(5, sample=4)["value"] == "27"
    assert s.form.preview.seq == 5
    assert s.form._copy_first is None
    assert [e for e in s.events if e["event"] == "field_copy_observed"] == [
        dict(event="field_copy_observed", seq=5, first=4)
    ]
