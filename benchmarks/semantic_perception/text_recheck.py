"""One further independent pair of direct text publications within the original deadline."""

from copy import copy

import cv2 as cv

if __package__:
    from .edit_intent import same_readings
    from .text_drag import _FRESH_MS, _WINDOW_MS, _crop, _reading
else:
    from edit_intent import same_readings
    from text_drag import _FRESH_MS, _WINDOW_MS, _crop, _reading


class TextRecheck:
    """Cannot dispatch, infer speech, rebind a target, or restart either clock."""

    def __init__(self, proof, speech, sent, button):
        self.voice = getattr(speech, "current", None)
        self.revision = getattr(speech, "revision", None)
        self.gaps = getattr(speech, "discontinuities", None)
        self.button = (button["id"], button["text"], tuple(button["box"])) if button else None
        self.sent = sent
        self.onset = self.last = self.packet = self.first = self.final = None
        self.count = 0
        # Share the pre-drag observations only. Neither post-drag observation
        # nor the approval of the main reader may be copied to the new pair.
        self.proof = copy(proof)
        self.start_ms = proof.start[1] if proof.valid else None
        self.active = bool(
            proof.valid
            and proof.first is None
            and self.voice
            and self.voice.final
            and self.voice.id == sent["uid"]
            and self.button
            and type(self.revision) is int
            and type(self.gaps) is int
        )
        self.voice_ok = self.active

    def stop(self):
        self.active = False
        self.proof = self.packet = None
        return False

    def voice_allows(self, speech, state):
        """Latch a speech conflict independently of either visual proof."""
        if self.voice_ok and self._speech(speech, state):
            return True
        self.voice_ok = False
        return self.stop()

    def _speech(self, speech, state):
        if speech.discontinuities != self.gaps or not speech.sentences or speech.sentences[-1] != self.voice:
            return False
        if speech.ready and speech.current == self.voice:
            return self.onset is None and speech.revision == self.revision
        if not speech.ready:
            onset = speech.onset_ms
            if (
                self.final
                or speech.revision != self.revision + 1
                or onset is None
                or not self.start_ms < onset <= state["ms"]
                or self.onset not in (None, onset)
            ):
                return False
            self.onset = onset
            return True
        final = speech.latest_final
        if (
            self.onset is None
            or not final
            or final.text
            or speech.revision != self.revision + 2
            or final.id != self.voice.id + 1
            or final.onset_ms != self.onset
            or not self.onset <= final.end_ms <= state["ms"]
            or self.final not in (None, final)
        ):
            return False
        self.final = final
        return True

    def check(self, image, state, speech, primary, sent, item, packet):
        if not self.active or not self.voice_ok or (speech.ready and (not self.final or not self.proof.confirmed)):
            return self.stop()
        seq, ms = state["seq"], state["ms"]
        first_ms, identity, surface = primary.first
        if (
            not packet
            or not item
            or item.get("action") != "confirm"
            or any(sent.get(k) != self.sent[k] for k in ("uid", "action", "request", "option", "binding", "points"))
            or any(item.get(k) != sent[k] for k in ("uid", "option", "request"))
            or self.button != (item["target"], item["label"], tuple(item["box"]))
            or self.last is None
            and first_ms != ms
            or self.last
            and (seq != self.last[0] + 1 or not 0 < ms - self.last[1] <= 250)
            or not primary.valid
            and (not primary.confirmed or ms - first_ms <= _WINDOW_MS)
            or not 0 < ms - primary.start[1] <= 2 * _WINDOW_MS
            or state.get("phase") == "baseline"
            or state.get("reset")
            or ms > state.get("expires_ms", ms)
        ):
            return self.stop()
        current = _reading(image, state, item["binding"])
        if (
            current != (identity, packet[2:4])
            or (state.get("stream"), state.get("epoch"), image.shape) != primary.source
            or cv.norm(_crop(image, primary.canvas), surface, cv.NORM_INF) > 2
            or packet[:2] != primary.source[:2]
        ):
            return self.stop()
        self.last = seq, ms
        if self.packet != packet:
            if self.packet and not same_readings(self.packet, packet):
                return self.stop()
            self.packet = packet
            self.count += 1
        if self.first is None:
            self.first = packet[3]
        # Wait out the first publication's freshness while checking continuity.
        # A third and fourth independent publication must BOTH qualify by
        # the dispatch deadline. Never move the new reader's anchor again.
        if self.count < 3 or packet[3] - self.first <= _FRESH_MS:
            return False
        if not primary.confirmed:
            return self.stop()
        verified = self.proof.reacquired(image, state, item["binding"])
        if not self.proof.valid:
            return self.stop()
        return bool(verified and self.count >= 4 and self.final and not primary.valid and ms - first_ms > _WINDOW_MS)
