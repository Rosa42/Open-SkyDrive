"""Bounded, observation-only evidence during one undecoded speech interval."""

from copy import copy

import cv2 as cv

if __package__:
    from .placement import _PANEL_TTL_MS
    from .edit_intent import same_readings
else:
    from placement import _PANEL_TTL_MS
    from edit_intent import same_readings


class GraphicStudy:
    """Independent of the ordinary drag receipt. No method returns an action."""

    def __init__(self, proof, speech, sent):
        self.proof = copy(proof)
        self.proof.stationary = None
        self.sent = sent
        self.sentence = getattr(speech, "current", None)
        self.revision = getattr(speech, "revision", None)
        self.gaps = getattr(speech, "discontinuities", None)
        self.onset = self.initial = self.last = self.packet = self.endpoint_stamp = None
        self.panel = self.button = None
        self.checked = self.proof.stamp[2:]
        self.active = bool(
            self.sentence
            and self.sentence.id == sent["uid"]
            and self.sentence.final
            and sent["action"] == "place"
            and sent["binding"].get("inspector")
            and not sent["binding"].get("caption")
            and type(self.revision) is int
            and type(self.gaps) is int
        )

    def stop(self):
        self.active = False
        self.initial = self.last = self.proof.stationary = self.endpoint_stamp = None
        return False

    def bind(self, rows, button):
        if not rows or not button:
            return self.stop()
        stream, epoch, seq, ms = self.proof.stamp
        if rows[:2] != (stream, epoch) or not rows[2] < seq or not 0 <= ms - rows[3] <= _PANEL_TTL_MS:
            return self.stop()
        self.panel = rows
        self.button = button["id"], tuple(button["box"]), button["text"]

    def panel_unchanged(self, rows, button, state):
        seq, ms = self.checked
        if (
            not self.active
            or not self._current(state)
            or not rows
            or not self.panel
            or not button
            or not 0 < state["ms"] - ms <= 250
            or state["seq"] != seq + 1
            or not 0 <= state["ms"] - rows[3] <= _PANEL_TTL_MS
            or rows[2] >= state["seq"]
            or self.button != (button["id"], tuple(button["box"]), button["text"])
            or (rows != self.panel and not same_readings(self.panel, rows))
        ):
            return self.stop()
        self.checked = state["seq"], state["ms"]
        return True

    def _current(self, state):
        stream, epoch, seq, ms = self.proof.stamp
        return (
            (state.get("stream"), state.get("epoch")) == (stream, epoch)
            and not state.get("reset")
            and state.get("phase") != "baseline"
            and seq < state["seq"]
            and 0 < state["ms"] - ms <= 6400
            and state["ms"] <= state.get("expires_ms", state["ms"])
        )

    def listening(self, speech, state):
        if not self.active or self.endpoint_stamp or not self._current(state) or speech.ready:
            return self.stop()
        onset = speech.onset_ms
        if (
            speech.discontinuities != self.gaps
            or speech.revision != self.revision + 1
            or not speech.sentences
            or speech.sentences[-1] != self.sentence
            or onset is None
            or not self.proof.stamp[3] < onset <= state["ms"]
            or self.onset not in (None, onset)
        ):
            return self.stop()
        self.onset = onset
        return True

    def _continuous(self, image, state, binding):
        seq, ms = state["seq"], state["ms"]
        x, y, r, b = binding["box"]
        surface = image[y:b, x:r]
        (track,) = [o for o in state["objects"] if o.get("id") == binding["id"]]
        if self.last:
            old_seq, old_ms = self.last
            _, ident, since, sample = self.initial
            if (
                seq != old_seq + 1
                or not 0 < ms - old_ms <= 250
                or ident != binding
                or track["since"] != since
                or surface.shape != sample.shape
                or cv.norm(surface, sample, cv.NORM_INF) > 2
            ):
                return False
        else:
            self.initial = self.packet, binding.copy(), track["since"], surface.copy()
        self.last = seq, ms
        return True

    def observe(self, image, state, item, stamp):
        if not self.active or self.onset is None or self.endpoint_stamp:
            return
        if not item or not stamp:
            if self.last:
                self.stop()
            return
        q, ms = stamp
        if (
            item.get("action") != "confirm"
            or not self._current(state)
            or any(item.get(k) != self.sent[k] for k in ("uid", "option", "request"))
            or not self.proof.stamp[2] < q < state["seq"]
            or not self.proof.stamp[3] < ms <= state["ms"] <= ms + _PANEL_TTL_MS
            or (self.packet and stamp != self.packet and not (q > self.packet[0] and ms > self.packet[1]))
        ):
            self.stop()
            return
        self.packet = stamp
        binding = item["binding"]
        if (
            binding.get("kind") != "placement"
            or binding.get("caption")
            or not self.proof._matches(image, state, binding)
            or not self._continuous(image, state, binding)
        ):
            self.stop()
            return
        # Insist on a second full direct reading captured after the first
        # reading's validity window. The original dispatch deadlines remain
        # in force, and the immutable first crop must agree on every tick.
        if ms - self.initial[0][1] <= _PANEL_TTL_MS:
            return
        if not self.proof.reacquired(image, state, binding):
            self.stop()

    def endpoint(self, speech, state):
        if not self.active or self.onset is None:
            return
        final = speech.latest_final
        still = self.proof.stationary
        if (
            not self._current(state)
            or not speech.ready
            or not final
            or final.text
            or not speech.sentences
            or speech.sentences[-1] != self.sentence
            or speech.discontinuities != self.gaps
            or speech.revision != self.revision + 2
            or final.id != self.sentence.id + 1
            or final.onset_ms != self.onset
            or not self.onset <= final.end_ms <= state["ms"]
            or not still
            or still[-1] < 2
            or self.endpoint_stamp not in (None, final)
        ):
            self.stop()
            return
        self.endpoint_stamp = final

    def readback(self, image, state, binding):
        if not self.active or self.endpoint_stamp is None:
            return False
        if (
            not self._current(state)
            or not self.proof._matches(image, state, binding)
            or not self._continuous(image, state, binding)
            or not self.proof.reacquired(image, state, binding)
        ):
            return self.stop()
        return True
