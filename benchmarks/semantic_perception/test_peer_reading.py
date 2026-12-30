"""A moving object's own label is still a label on a stationary tick."""

from types import SimpleNamespace

import numpy as np
import pytest

if __package__:
    from . import continuous_target as targets
    from .caption_proof import CaptionProof
else:
    import continuous_target as targets
    from caption_proof import CaptionProof


def run(fault=None):
    frame = np.zeros((180, 400, 3), dtype=np.uint8)
    plan = dict(targets=["Aster", "Birch"], release=["Clear all"], avoid=["Fir"])
    chosen = dict(target=5, label="Aster", evidence="Follow Aster", source="speech")
    active = [240, 40, 347, 123]
    label = {"excluded": "Fir", "release": "Clear all", "target": "Aster", "qualified": "Not Birch"}.get(fault, "Birch")
    extra = {"other_target": "Aster", "parent_veto": "Wait", "other_excluded": "Fir"}.get(fault, "37")
    raw = [dict(text=label, box=[60, 43, 128, 64]), dict(text=extra, box=[77, 75, 108, 92])]
    if fault == "raw_conflict":
        raw.append(dict(text="unless", box=[47, 62, 120, 74]))
    if fault == "wrong_raw":
        raw[0] = dict(raw[0], text="Stop")
    if fault == "displaced":
        raw[1] = dict(raw[1], box=[97, 75, 128, 92])

    def scene(q):
        return dict(seq=q, ms=80 * q, stream="one", epoch=2, phase="quiet", objects=[])

    proof = CaptionProof(scene(1), frame, chosen, 4)
    for q, x in enumerate((40, 37, 34, 34), 2):
        st = scene(q)
        if fault == "never_moved":
            x = 34
        stamp = dict(seq=2, ms=160)
        pair = [
            dict(text=label, box=[x + 20, 43, x + 88, 64]),
            dict(text=extra, box=[x + 37, 75, x + 68, 92]),
        ]
        peer = dict(
            id=10,
            box=[x, 30, x + 112, 105],
            status="moved" if q < 5 else "tracked",
            since=1,
            text=label + " " + extra,
            text_rows=pair,
            evidence=dict(text=stamp, moving_text=stamp),
        )
        if fault == "gap" and q == 3:
            st["reset"] = True
        if fault == "lost" and q == 3:
            peer["status"] = "lost"
        if fault == "new_identity" and q == 3:
            peer["id"] = 12
        if fault == "changed_text" and q == 3:
            peer["text"] = "Aster 12"
        if fault == "identity_swap" and q == 3:
            peer["text_rows"][0]["text"] = "Aster"
        if fault == "jump" and q == 3:
            peer["box"] = [210, 30, 322, 105]
        if fault == "shape" and q == 3:
            peer["box"] = [0, 5, 309, 124]
        if fault == "prior_projection" and q == 3:
            peer["text_projection"] = dict(owner=55)
        if fault == "reused_id" and q == 3:
            peer["since"] = 3
        if fault == "absent_since":
            peer["since"] = None
        if fault == "stale" and q == 5:
            peer["evidence"]["moving_text"] = dict(seq=1, ms=80)
        st["objects"].append(peer)
        item = dict(
            id=11,
            text=label,
            box=[56, 45, 118, 62],
            status="tracked",
            since=2,
            evidence=dict(text=stamp),
        )
        if fault == "partial":
            item["box"] = [54, 45, 166, 62]
        if fault == "cropped":
            item["box"] = [74, 43, 122, 64]
        if fault == "half_hidden":
            peer["text_rows"][0]["box"] = [20, 43, 116, 64]
        if fault == "unbound":
            item["evidence"]["text"] = dict(seq=3, ms=240)
        if fault == "reappeared":
            item["status"] = "reappeared"
        if fault == "unknown":
            item["status"] = "ambiguous"
        if q == 5:
            st["objects"].append(item)
            if fault == "duplicate":
                st["objects"].append(dict(item, id=20))
            if fault == "two_owners":
                st["objects"].append(dict(peer, id=13))
            if fault == "nearby":
                st["objects"].append(dict(item, id=14, box=[122, 43, 166, 64], text="later"))
            if fault == "duplicate_elsewhere":
                st["objects"].append(dict(peer, id=40, box=[254, 140, 372, 169]))
            if fault == "peer_other_label":
                st["objects"].append(dict(item, id=17, box=[254, 145, 345, 168], text="Fir"))
            if fault == "intersect":
                active = [134, 40, 255, 120]
            if fault == "stop":
                st["objects"].append(dict(item, id=15, box=[260, 147, 321, 171], text="Stop"))
            if fault == "title":
                st["objects"].append(dict(item, id=16, box=[187, 2, 397, 24], text="Not active / Aster"))
        delivery = None
        if q == 4 and fault != "missing_raw":
            sample = SimpleNamespace(seq=2, ms=160, stream="one", epoch=2, image=frame)
            delivery = sample, (), raw
        if q == 5 and fault == "superseded":
            sample = SimpleNamespace(seq=4, ms=320, stream="one", epoch=2, image=frame)
            delivery = sample, (), []
        proof.observe(st, frame, 5 if fault == "revision" and q == 4 else 4, delivery)
    if fault == "older_ocr":
        st = dict(st, seq=6, ms=480)
        proof.observe(st, frame, 4, None)
    if fault == "other_hold":
        chosen = dict(chosen, target=7)
    request = chosen["evidence"] if fault != "new_voice" else "Follow Birch"
    if fault == "no_proof":
        proof = None
    if not fault:
        assert targets.locate(st, plan["targets"], request, excluded=plan["release"] + plan["avoid"]) is None
    return targets.occluded_request(st, plan, chosen, active, request, caption=proof)


def test_same_direct_and_projected_row_of_a_stationary_peer():
    assert run()


@pytest.mark.parametrize(
    "fault",
    """excluded release target qualified other_target parent_veto other_excluded raw_conflict wrong_raw displaced
    never_moved gap lost new_identity changed_text stale partial unbound reappeared unknown duplicate two_owners
    nearby intersect stop title missing_raw superseded revision other_hold new_voice no_proof
    identity_swap jump shape prior_projection reused_id absent_since duplicate_elsewhere peer_other_label
    cropped half_hidden older_ocr""".split(),
)
def test_identity_or_caption_conflict_still_revokes_continuation(fault):
    assert not run(fault)
