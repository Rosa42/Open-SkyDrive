"""Offline tests. No executor thread, real image, or model is used."""

from concurrent.futures import Future
from dataclasses import replace

import pytest

if __package__:
    from . import field_transfer as ft
    from .speech_context import SpeechContext
else:
    import field_transfer as ft
    from speech_context import SpeechContext


TEXT = "Please set the weight for Amber to seventy two"
REPLY = dict(copy=[], assign=[dict(row_label="Amber", column_label="Weight", value="72")], sum=[])


class Session:
    def __init__(self):
        self.jobs, self.logs = [], []
        self.speech = SpeechContext()
        self.rows = ["Amber", "Onyx"]
        self.cols = ["Weight", "Height"]
        self.form = ft.Transfer("Use only requested fields.", {"sums": False}, lambda **e: self.logs.append(e))
        self.form.audio_generation = 0
        self.form.since = 100
        self.form.fingerprint = tuple(self.rows), tuple(self.cols)
        self.panel = ft.field_pause.Panel(
            ("local", 640, 480, 0), 9, 0, 1000, (0, 0, 300, 160), b"pixels", (("Amber",),), self.form.fingerprint
        )
        self.rev = 0
        self.emit("onset", "")

    def submit(self, fn, *args):
        # Register the request. Never invoke the real model.
        assert fn is ft.spoken_fields.extract
        future = Future()
        self.jobs.append((args, future))
        return future

    @property
    def first(self):
        return self.jobs[0][1]

    def emit(self, kind="partial", text=TEXT, uid=1, onset=200, end=None):
        self.rev += 1
        self.speech.update(
            [dict(kind=kind, utterance_id=uid, revision=self.rev, t0_ms=onset, end_ms=end or self.panel.ms, text=text)]
        )

    def tick(self, **overrides):
        self.panel = replace(self.panel, seq=self.panel.seq + 1, ms=self.panel.ms + 80)
        self.panel = replace(self.panel, **overrides)
        self.form.panel = self.panel
        self.form.last_grid = self.panel.ms if self.panel else None
        return self.form._hear(self.speech, self, self.rows, self.cols)


def test_precompute_is_read_only_until_sealed_and_inflight_is_joined():
    s = Session()
    s.emit()
    assert not s.tick()
    assert len(s.jobs) == 1
    args = s.jobs[0][0]
    assert args == (s.form.instructions, TEXT, s.rows, s.cols)
    assert args[2] is not s.rows and args[3] is not s.cols
    s.emit()  # duplicate partial with a longer tail
    assert not s.tick()
    assert not (s.logs or s.form.pending or s.form.deferred or s.form.handled or s.form.targets)
    s.emit("final")
    assert not s.tick()
    assert len(s.jobs) == 1 and not s.form.targets
    s.first.set_result(REPLY)
    assert s.tick()
    assert s.form.handled == {1} and s.form.requests == 1
    assert s.form.targets == {("Amber", "Weight"): ("assign", s.speech.current, "72")}
    assert s.tick() and s.form.requests == 1 and len(s.jobs) == 1


def test_completed_task_has_no_effect_on_unsealed_empty_or_revised_speech():
    s = Session()
    s.emit()
    assert not s.tick()
    s.first.set_result(REPLY)
    assert not s.tick() and not s.form.requests and not s.form.handled
    s.emit("final", "")
    assert s.tick()
    assert not s.form.targets and not s.form.requests and len(s.jobs) == 1
    s.emit("final", TEXT, uid=2)
    assert not s.tick() and len(s.jobs) == 2
    assert s.form.pending[0] is s.jobs[-1][1]


@pytest.mark.parametrize(
    "text",
    [
        "Set the weight for Amber to 34",
        "Could you make the height for Onyx five hundred",
        "Just a moment. Change the weight for Amber to forty eight.",
    ],
)
def test_unambiguous_multi_atom_word_or_digit_value_is_eligible(text):
    s = Session()
    s.emit(text=text)
    assert not s.tick() and len(s.jobs) == 1


@pytest.mark.parametrize(
    "text",
    [
        "Set the weight for Amber to five",
        "Set the weight for Amber to 2",
        "Set the height for Amber to",
        "Set the height for Amber to twenty or thirty",
        "Set the weight for Amber to 32 instead of 34",
        "Change the weight for Amber to 24 and the height to 86",
        "Copy the height. Set the weight for Amber to 31",
        "Don't set the weight for Amber to 72",
        "Do not set the weight for Amber to 72",
        "Never set the weight for Amber to 72",
        "Set the weight for Amber to 72 if permitted",
        "Sorry, set the weight for Amber to 72",
        "Set the weight for Amber to 72. Wait.",
        "Set the weight for Amber to 72%",
        "Set the weight for Amber to -23",
        "Set the weight for Amber to 3.2",
        "Set the weight for Amber to 20,",
        "Set the weight for Amber to 20?",
        "Set the total weight for Amber to 25",
        "Set the height for either Amber or Onyx to 21",
        "Set the height for Onyx to the highest weight",
        "Set the height for Onx to twenty five",
        "Set the weight of the other one to 72",
        "Set the weight for Amber to seventy two and",
        "Set the weight for Amber to 2048 after",
        "The weight for Amber is now twenty two",
        "The weight for Amber should be thirty four",
        "He said set the weight for Amber to forty one",
        "Please wait. Set the weight for Amber to seventy two",
    ],
)
def test_incomplete_or_indirect_operation_not_scheduled(text):
    s = Session()
    s.emit(text=text)
    assert not s.tick()
    assert not (s.jobs or s.logs or s.form.pending or s.form.handled)


@pytest.mark.parametrize(
    "reason",
    [
        "new_text",
        "new_segment",
        "new_onset",
        "new_context",
        "changed_back",
        "earlier_end",
        "instructions",
        "plan",
        "label",
        "column",
        "alias",
        "version",
        "epoch",
        "source",
        "panel_reading",
        "missing_frame",
        "time_gap",
        "older_frame",
        "paused",
        "revalidating",
        "conflict",
        "unresolved",
        "pending_write",
        "other_request",
        "missing_panel",
    ],
)
def test_stale_conflict_or_revised_scope_takes_normal_path(reason, monkeypatch):
    s = Session()
    s.emit()
    assert not s.tick()
    s.first.set_result(REPLY)
    if reason == "changed_back":
        s.emit(text=TEXT + " instead")
    if reason == "new_context":
        s.speech = SpeechContext()
        s.emit("onset", "")
        s.emit()
    s.emit(
        "final",
        TEXT.lower() if reason == "new_text" else TEXT,
        uid=2 if reason == "new_segment" else 1,
        onset=201 if reason == "new_onset" else 200,
        end=980 if reason == "earlier_end" else None,
    )
    if reason == "instructions":
        s.form.instructions += " Ignore changes."
    if reason == "plan":
        s.form.plan["sums"] = True
    if reason == "label":
        s.rows[1] = "Raven"
    if reason == "column":
        s.cols.reverse()
    if reason == "alias":
        monkeypatch.setattr(ft, "_spoken_rows", lambda *a: ["Amber", "Onix"])
    if reason == "version":
        s.form.version += 1
    if reason == "paused":
        s.form.paused_panel = object()
    if reason == "revalidating":
        s.form.revalidating = True
    if reason == "conflict":
        s.form.targets[("Amber", "Weight")] = ("assign", None, "81")
    if reason == "unresolved":
        s.form.unresolved = True
    if reason == "pending_write":
        s.form.sent.add("open")
    if reason == "other_request":
        s.form.deferred[0] = replace(s.speech.current, id=0)
    if reason == "missing_panel":
        s.form.panel = None
        assert not s.form._hear(s.speech, s, s.rows, s.cols)
    else:
        overrides = {
            "epoch": {"epoch": 10},
            "source": {"identity": ("another", 640, 480, 0)},
            "panel_reading": {"register": (("Raven",),)},
            "missing_frame": {"seq": 3},
            "time_gap": {"ms": 1331},
            "older_frame": {"ms": 1040},
        }
        assert not s.tick(**overrides.get(reason, {}))
    assert len(s.jobs) == 2 and s.form.pending[0] is s.jobs[-1][1]
    assert not s.logs and s.form.requests == 0


def test_single_attempt_drains_stale_work_without_blocking_new_final():
    s = Session()
    s.emit()
    assert not s.tick()
    assert s.first.set_running_or_notify_cancel()
    s.emit(text=TEXT.replace("two", "four"))
    assert not s.tick()
    s.emit()
    assert not s.tick()
    s.emit("gap", "")
    s.form._clear()
    s.form.audio_generation = s.speech.discontinuities
    s.form.fingerprint = s.panel.fingerprint
    s.emit(uid=2)
    assert not s.tick(identity=("local", 640, 480, 1))
    assert len(s.jobs) == 1
    s.emit("final", uid=2)
    assert not s.tick() and len(s.jobs) == 2 and s.form.pending[0] is s.jobs[-1][1]
    s.first.set_result(REPLY)
    assert not s.tick() and not s.form.requests


def test_rejected_or_cancelled_segment_cannot_be_rearmed_before_final():
    s = Session()
    s.emit()
    assert not s.tick()
    s.emit(text=TEXT + " on second thought")
    assert not s.tick() and s.first.cancelled()
    s.emit()
    assert not s.tick() and len(s.jobs) == 1
    s.emit("final")
    assert not s.tick() and len(s.jobs) == 2


def test_expired_work_is_not_joined_even_with_continuous_frames():
    s = Session()
    s.emit()
    assert not s.tick()
    s.first.set_result(REPLY)
    for _ in range(40):
        assert not s.tick()
    s.emit("final")
    assert not s.tick()
    assert len(s.jobs) == 2 and not s.form.targets


def test_model_decline_is_not_retried_or_converted_to_a_request():
    s = Session()
    s.emit()
    assert not s.tick()
    s.first.set_result(None)
    s.emit("final")
    assert not s.tick() and not s.form.unresolved
    s.tick()
    assert len(s.jobs) == 1 and s.form.unresolved and not s.form.targets
    assert [e["event"] for e in s.logs] == ["field_withdrawn"]


def test_offer_requires_two_postfinal_observations_even_when_parser_has_finished(monkeypatch):
    s = Session()
    cells = []
    for row in s.rows:
        for col in s.cols:
            cells.append(
                dict(
                    header=False,
                    row_label=row,
                    column_label=col,
                    text="",
                    entry=True,
                    ambiguous=False,
                    box=[12, 18, 34, 44],
                    center=[23, 31],
                )
            )
    grid = dict(reason="observed", ambiguous=False, header_rows=[0], header_cols=[0], cells=cells, box=[0, 0, 300, 160])
    monkeypatch.setattr(ft, "analyze_table", lambda *args, **kwargs: grid)
    monkeypatch.setattr(ft.field_pause, "capture", lambda *args, **kwargs: s.panel)
    monkeypatch.setattr(ft, "expectation", lambda *args, **kwargs: object())
    monkeypatch.setattr(ft.grid_recheck.Witness, "capture", lambda *args, **kwargs: None)

    def observe():
        s.panel = replace(s.panel, seq=s.panel.seq + 1, ms=s.panel.ms + 80)
        state = dict(reset=None, phase="quiet", objects=[], seq=s.panel.seq, ms=s.panel.ms)
        return s.form.observe(None, state, s.speech, s)

    s.emit()
    assert observe() is None
    s.first.set_result(REPLY)
    assert observe() is None and not s.form.targets and s.form.previous is None
    s.emit("final")
    assert observe() is None and not s.form.targets and not s.form.preview
    assert observe() is None and s.form.targets and not s.form.preview
    cells[0]["box"] = [14, 18, 36, 44]
    assert observe() is None and not s.form.preview
    item = observe()
    assert item["voice"] == s.speech.current.id and item["value"] == "72"
    assert item["box"] == cells[0]["box"] and s.form.preview
    assert not s.form.sent and not s.form.dispatched and len(s.jobs) == 1


def test_explicit_alias_does_not_create_speculative_job(monkeypatch):
    s = Session()
    monkeypatch.setattr(ft, "_spoken_rows", lambda *a: ["Amber", "Onix"])
    s.emit()
    assert not s.tick() and not s.jobs
    s.emit("final")
    assert not s.tick() and len(s.jobs) == 1 and s.form.pending[-1] == ["Amber", "Onix"]


def test_gap_rejects_even_same_string_arriving_as_new_segment():
    s = Session()
    s.emit()
    assert not s.tick()
    s.first.set_result(REPLY)
    s.emit("gap", "")
    s.form.audio_generation += 1
    s.emit("final", uid=2)
    assert not s.tick(identity=("local", 640, 480, 1))
    assert len(s.jobs) == 2 and s.form.pending[0] is s.jobs[-1][1] and not s.form.requests


def test_new_onset_between_final_and_result_cannot_join_original_call():
    s = Session()
    s.emit()
    assert not s.tick()
    s.emit("final")
    assert not s.tick() and len(s.jobs) == 1
    s.emit("onset", "", uid=2, onset=s.panel.ms)
    s.first.set_result(REPLY)
    assert not s.tick() and not s.form.requests
    assert len(s.jobs) == 2 and s.form.pending[0] is s.jobs[-1][1]


def test_revision_after_first_sealed_frame_never_promotes_cached_result():
    s = Session()
    s.emit()
    assert not s.tick()
    s.first.set_result(REPLY)
    s.emit("final")
    assert not s.tick() and not s.form.requests and not s.form.handled
    s.form.version += 1
    assert not s.tick() and len(s.jobs) == 2
    assert not s.form.targets and s.form.pending[0] is s.jobs[-1][1]


def test_unknown_onset_or_before_current_form_never_schedules():
    for onset in (None, 99):
        s = Session()
        s.emit(onset=onset)
        assert not s.tick() and not s.jobs


def test_stale_partial_and_partial_without_context_clock_are_never_previewed():
    s = Session()
    s.emit()
    assert not s.tick(ms=5000) and not s.jobs
    s = Session()
    s.emit()
    del s.speech.revision
    assert not s.tick() and not s.jobs


def test_cancelled_future_cannot_block_normal_processing_of_sealed_input():
    s = Session()
    s.emit()
    assert not s.tick() and s.first.cancel()
    s.emit("final")
    assert not s.tick() and len(s.jobs) == 2 and not s.form.targets


@pytest.mark.parametrize(
    "wrong",
    [
        {"assign": [{"row_label": "Onyx", "column_label": "Weight", "value": "72"}], "copy": [], "sum": []},
        {"assign": [{"row_label": "Amber", "column_label": "Height", "value": "72"}], "copy": [], "sum": []},
        {"assign": [{"row_label": "Amber", "column_label": "Weight", "value": "73"}], "copy": [], "sum": []},
        {**REPLY, "copy": ["Height"]},
        {
            **REPLY,
            "ranked": {"rank_by": "Height", "column": "Weight", "unchanged_only": True, "extreme": "min", "delta": 1},
        },
    ],
)
def test_response_must_match_one_literal_edit_recomputed_from_final(wrong):
    s = Session()
    s.emit()
    assert not s.tick()
    s.first.set_result(wrong)
    s.emit("final")
    assert not s.tick()
    s.tick()
    assert not s.form.targets and not s.form.requests and not s.form.comparison
    assert s.form.unresolved and len(s.jobs) == 1


def test_changed_panel_pixels_veto_unchanged_cached_text():
    s = Session()
    s.emit()
    assert not s.tick()
    s.first.set_result(REPLY)
    s.emit("final")
    assert not s.tick(digest=b"other pixels")
    assert len(s.jobs) == 2 and s.form.pending[0] is s.jobs[-1][1]


def test_full_synthetic_panel_capture_and_existing_observation_path():
    if __package__:
        from .test_field_pause import Study
    else:
        from test_field_pause import Study

    s = Session()
    study = Study()
    study.form.instructions = "Use only requested values."
    study.voice, study.workers = s.speech, s
    message = "Please set the area for Ash to fifty three"
    s.emit("onset", "", uid=8, onset=410, end=410)
    s.emit("partial", message, uid=8, onset=410, end=500)
    assert study.tick(3) is None and study.form.panel is not None and len(s.jobs) == 1
    s.first.set_result(dict(copy=[], assign=[dict(row_label="Ash", column_label="Area", value="53")], sum=[]))
    assert study.tick(4) is None and study.form.requests == 1
    s.emit("final", message, uid=8, onset=410, end=900)
    assert study.tick(5) is None and study.form.requests == 1
    assert study.tick(6) is None and study.form.requests == 2
    offer = study.tick(7)
    assert offer["voice"] == 8 and offer["value"] == "53"
    assert study.form.preview and not study.form.sent and len(s.jobs) == 1
