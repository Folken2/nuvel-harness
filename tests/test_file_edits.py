"""Changing a saved file's content: exact edits, JSON Patch and rewrite, each behind a
version guard, each answering with a value the model reads."""

from __future__ import annotations

import json

from harness.files.edits import Edit, EditApplied, EditRefused, apply_edits, apply_json_patch, rewrite

TEXT = "# Plan\n\nShip in March.\nReview in March.\n"


def _refused(result: EditApplied | EditRefused) -> EditRefused:
    assert isinstance(result, EditRefused), result
    return result


def _applied(result: EditApplied | EditRefused) -> EditApplied:
    assert isinstance(result, EditApplied), result
    return result


def test_an_exact_edit_changes_the_one_match() -> None:
    done = _applied(apply_edits(TEXT, [Edit(old="Ship in March", new="Ship in April")], based_on=3, current=3))
    assert done.content == "# Plan\n\nShip in April.\nReview in March.\n"
    assert done.based_on == 3
    assert done.answer(version=4) == {"ok": True, "version": 4}


def test_edits_apply_in_order_each_to_the_result_before() -> None:
    done = _applied(
        apply_edits(TEXT, [Edit(old="Ship in March", new="Ship soon"), Edit(old="soon", new="in May")], based_on=1, current=1)
    )
    assert "Ship in May." in done.content


def test_no_match_names_the_edit() -> None:
    refused = _refused(apply_edits(TEXT, [Edit(old="Plan", new="Roadmap"), Edit(old="June", new="July")], based_on=1, current=1))
    assert refused.reason == "no_match"
    assert (refused.edit_index, refused.matches) == (1, 0)
    assert "Edit 2" in refused.message
    assert refused.answer() == {
        "ok": False,
        "error": "no_match",
        "message": refused.message,
        "current_version": 1,
        "edit": 1,
        "matches": 0,
    }


def test_several_matches_say_how_many() -> None:
    refused = _refused(apply_edits(TEXT, [Edit(old="in March", new="in May")], based_on=1, current=1))
    assert refused.reason == "several_matches"
    assert (refused.edit_index, refused.matches) == (0, 2)
    assert "2 places" in refused.message


def test_a_failed_batch_changes_nothing() -> None:
    original = TEXT
    _refused(apply_edits(original, [Edit(old="Plan", new="Roadmap"), Edit(old="nope", new="x")], based_on=1, current=1))
    assert original == TEXT


def test_a_stale_version_is_refused_before_anything_else() -> None:
    refused = _refused(apply_edits(TEXT, [Edit(old="nope", new="x")], based_on=2, current=3))
    assert refused.reason == "stale_version"
    assert refused.current_version == 3
    assert "v3" in refused.message and "v2" in refused.message


def test_a_no_op_edit_is_not_reported_as_done() -> None:
    refused = _refused(apply_edits(TEXT, [Edit(old="Plan", new="Plan")], based_on=1, current=1))
    assert refused.reason == "no_change"
    assert refused.edit_index == 0


def test_edits_that_cancel_out_change_nothing() -> None:
    refused = _refused(
        apply_edits(TEXT, [Edit(old="Plan", new="Roadmap"), Edit(old="Roadmap", new="Plan")], based_on=1, current=1)
    )
    assert refused.reason == "no_change"
    assert refused.edit_index is None


def test_an_empty_old_text_or_an_empty_list_is_refused() -> None:
    assert _refused(apply_edits(TEXT, [Edit(old="", new="x")], based_on=1, current=1)).reason == "empty_old"
    assert _refused(apply_edits(TEXT, [], based_on=1, current=1)).reason == "no_edits"


def test_json_patch_on_json_content() -> None:
    content = json.dumps({"title": "Q3", "slides": [{"title": "Intro"}]}, indent=2)
    done = _applied(
        apply_json_patch(content, [{"op": "replace", "path": "/slides/0/title", "value": "Hello"}], based_on=5, current=5)
    )
    assert json.loads(done.content) == {"title": "Q3", "slides": [{"title": "Hello"}]}
    assert done.content == json.dumps(json.loads(done.content), indent=2, ensure_ascii=False)


def test_json_patch_refusal_names_the_operation_and_path() -> None:
    refused = _refused(apply_json_patch('{"a": 1}', [{"op": "remove", "path": "/b"}], based_on=1, current=1))
    assert refused.reason == "bad_patch"
    assert (refused.edit_index, refused.path) == (0, "/b")
    assert refused.answer()["path"] == "/b"


def test_json_patch_needs_json_content() -> None:
    assert _refused(apply_json_patch("not json", [], based_on=1, current=1)).reason == "not_json"


def test_json_patch_that_changes_nothing_is_refused() -> None:
    refused = _refused(apply_json_patch('{"a": 1}', [{"op": "test", "path": "/a", "value": 1}], based_on=1, current=1))
    assert refused.reason == "no_change"


def test_json_patch_and_rewrite_check_the_version() -> None:
    assert _refused(apply_json_patch('{"a": 1}', [], based_on=1, current=2)).reason == "stale_version"
    assert _refused(rewrite(TEXT, "new", based_on=1, current=2)).reason == "stale_version"


def test_rewrite_replaces_everything_unless_it_is_the_same() -> None:
    assert _applied(rewrite(TEXT, "fresh", based_on=1, current=1)).content == "fresh"
    assert _refused(rewrite(TEXT, TEXT, based_on=1, current=1)).reason == "no_change"
