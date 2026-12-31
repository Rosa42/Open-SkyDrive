import pytest

import check_cards as cards


def test_check_does_not_equate_task_ids_and_evaluation():
    source = dict(id="x", instruction="One", config=[1], evaluator=dict(func="A"))
    assert cards.changed(source, dict(source)) == []
    assert cards.changed(source, dict(source, instruction="Two", evaluator={})) == ["evaluator", "instruction"]
    assert cards.changed(source, dict(source, caption=None)) == ["caption"]
    with pytest.raises(ValueError):
        cards.changed(source, dict(source, id="y"))


def test_pinned_list_rejects_partial_or_duplicate_inputs():
    for wrong in ({"gimp": ["a"]}, {"os": ["a"] * 360}, {"os": list(map(str, range(360)))}):
        with pytest.raises(ValueError):
            cards.tasks(wrong)
