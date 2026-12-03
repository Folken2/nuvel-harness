"""JSON Patch (RFC 6902) over plain JSON values: every operation, all or none, and a
refusal that names the operation that failed."""

from __future__ import annotations

import pytest

from harness.files.json_patch import PatchApplied, PatchRefused, apply_patch


def _applied(document: object, operations: list[dict[str, object]]) -> object:
    result = apply_patch(document, operations)
    assert isinstance(result, PatchApplied), result
    return result.document


def _refused(document: object, operations: list[dict[str, object]]) -> PatchRefused:
    result = apply_patch(document, operations)
    assert isinstance(result, PatchRefused), result
    return result


# The examples of the RFC's appendix, one per case.


def test_add_a_member() -> None:
    assert _applied({"foo": "bar"}, [{"op": "add", "path": "/baz", "value": "qux"}]) == {
        "foo": "bar",
        "baz": "qux",
    }


def test_add_into_an_array_shifts_the_rest() -> None:
    assert _applied({"foo": ["bar", "baz"]}, [{"op": "add", "path": "/foo/1", "value": "qux"}]) == {
        "foo": ["bar", "qux", "baz"]
    }


def test_add_with_a_dash_appends() -> None:
    assert _applied({"foo": ["bar"]}, [{"op": "add", "path": "/foo/-", "value": ["abc", "def"]}]) == {
        "foo": ["bar", ["abc", "def"]]
    }


def test_add_replaces_a_member_that_exists() -> None:
    assert _applied({"foo": 1}, [{"op": "add", "path": "/foo", "value": 2}]) == {"foo": 2}


def test_add_at_the_root_replaces_the_document() -> None:
    assert _applied({"foo": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_remove_a_member_and_an_element() -> None:
    assert _applied({"baz": "qux", "foo": "bar"}, [{"op": "remove", "path": "/baz"}]) == {"foo": "bar"}
    assert _applied({"foo": ["bar", "qux", "baz"]}, [{"op": "remove", "path": "/foo/1"}]) == {
        "foo": ["bar", "baz"]
    }


def test_replace_a_value() -> None:
    assert _applied({"baz": "qux", "foo": "bar"}, [{"op": "replace", "path": "/baz", "value": "boo"}]) == {
        "baz": "boo",
        "foo": "bar",
    }


def test_move_a_member_and_an_element() -> None:
    document = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}}
    assert _applied(document, [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}]) == {
        "foo": {"bar": "baz"},
        "qux": {"corge": "grault", "thud": "fred"},
    }
    assert _applied({"foo": ["all", "grass", "cows", "eat"]}, [{"op": "move", "from": "/foo/1", "path": "/foo/3"}]) == {
        "foo": ["all", "cows", "eat", "grass"]
    }


def test_copy_makes_an_independent_value() -> None:
    result = _applied({"a": {"b": 1}}, [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "replace", "path": "/c/b", "value": 2}])
    assert result == {"a": {"b": 1}, "c": {"b": 2}}


def test_test_passes_on_equal_values() -> None:
    document = {"baz": "qux", "foo": ["a", 2, "c"]}
    assert _applied(
        document,
        [{"op": "test", "path": "/baz", "value": "qux"}, {"op": "test", "path": "/foo/1", "value": 2}],
    ) == document


def test_test_fails_on_a_different_value() -> None:
    refused = _refused({"baz": "qux"}, [{"op": "test", "path": "/baz", "value": "bar"}])
    assert (refused.index, refused.op, refused.path) == (0, "test", "/baz")


def test_escaped_pointer_tokens() -> None:
    assert _applied({"/": 9, "~1": 10}, [{"op": "test", "path": "/~01", "value": 10}, {"op": "test", "path": "/~1", "value": 9}])


def test_json_equality_keeps_booleans_apart_from_numbers() -> None:
    _refused({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
    _refused({"a": [1]}, [{"op": "test", "path": "/a", "value": [True]}])
    assert _applied({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])


# Errors.


@pytest.mark.parametrize(
    ("document", "operation", "words"),
    [
        ({"foo": "bar"}, {"op": "add", "path": "/baz/bat", "value": "qux"}, "doesn't exist"),
        ({"foo": "bar"}, {"op": "remove", "path": "/baz"}, "doesn't exist"),
        ({"foo": "bar"}, {"op": "replace", "path": "/baz", "value": 1}, "doesn't exist"),
        ({"foo": [1]}, {"op": "add", "path": "/foo/2", "value": 1}, "out of range"),
        ({"foo": [1]}, {"op": "remove", "path": "/foo/-"}, "only with add"),
        ({"foo": [1]}, {"op": "replace", "path": "/foo/01", "value": 1}, "not an array index"),
        ({"foo": "bar"}, {"op": "add", "path": "foo", "value": 1}, "start with"),
        ({"foo": "bar"}, {"op": "add", "path": "/~2", "value": 1}, "escape"),
        ({"foo": "bar"}, {"op": "add", "path": "/foo"}, "value"),
        ({"foo": "bar"}, {"op": "move", "path": "/x"}, "from"),
        ({"foo": "bar"}, {"op": "invent", "path": "/x"}, "isn't a JSON Patch operation"),
        ({"foo": "bar"}, {"path": "/x"}, "op"),
        ({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"}, "into itself"),
        ({"foo": "bar"}, {"op": "remove", "path": ""}, "whole document"),
        ({"foo": "bar"}, {"op": "add", "path": "/foo/x", "value": 1}, "not an object or array"),
    ],
)
def test_a_refusal_names_the_operation_and_why(document: object, operation: dict[str, object], words: str) -> None:
    refused = _refused(document, [{"op": "test", "path": "", "value": document}, operation])
    assert refused.index == 1
    assert refused.op == operation.get("op")
    assert words in refused.message
    assert "operation 2" in refused.message


def test_all_or_none() -> None:
    document = {"items": [1, 2]}
    refused = _refused(document, [{"op": "add", "path": "/items/-", "value": 3}, {"op": "remove", "path": "/missing"}])
    assert refused.index == 1
    assert document == {"items": [1, 2]}


def test_the_input_is_never_changed() -> None:
    document = {"items": [1, 2]}
    assert _applied(document, [{"op": "add", "path": "/items/-", "value": 3}]) == {"items": [1, 2, 3]}
    assert document == {"items": [1, 2]}


def test_operations_must_be_objects() -> None:
    refused = _refused({}, ["add"])  # type: ignore[list-item]
    assert refused.index == 0 and "object" in refused.message
