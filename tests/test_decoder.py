"""Tests of the constrained decoder with a fake model."""

import json

import pytest

from src.decoder import Decoder
from tests.helpers import (
    PREFIX, function, random_model, scripted, text, written)


def values(
    decoder: Decoder, spec: dict[str, str], limit: int = 50
) -> tuple[dict[str, object], bytes]:
    """Fill the parameters and return the values and the written text."""
    ids: list[int] = []
    result = decoder.fill_parameters(ids, function("f", **spec), limit)
    return dict(result), written(ids)


def test_name_with_prefix_names() -> None:
    decoder = scripted(text("fn_add_numbers"))
    ids: list[int] = []
    assert decoder.choose_name(
        ids, ["fn_add", "fn_add_numbers"]
    ) == "fn_add_numbers"
    assert written(ids) == b'fn_add_numbers", "parameters": {'


def test_name_stops_at_shorter_name() -> None:
    decoder = scripted(text("fn_add") + [306])
    ids: list[int] = []
    assert decoder.choose_name(ids, ["fn_add", "fn_add_numbers"]) == "fn_add"
    assert written(ids) == b'fn_add", "parameters": {'


def test_name_is_always_declared() -> None:
    for seed in range(10):
        ids: list[int] = []
        name = random_model(seed).choose_name(ids, ["a_one", "b_two"])
        assert name in ("a_one", "b_two")


def test_numbers_with_multi_character_tokens() -> None:
    decoder = scripted([303, 304] + text("345") + [305])
    result, out = values(decoder, {"a": "number", "b": "number"})
    assert result == {"a": 265.0, "b": 345.0}
    assert out == b'"a": 265, "b": 345}}'


def test_negative_decimal_and_integer() -> None:
    decoder = scripted([308] + text("7,") + [307] + text("5") + [305])
    result, _ = values(decoder, {"n": "integer", "x": "number"})
    assert result == {"n": -7, "x": 3.5}
    assert isinstance(result["n"], int)
    assert isinstance(result["x"], float)


def test_boolean() -> None:
    decoder = scripted(text("false") + [305])
    result, out = values(decoder, {"ok": "boolean"})
    assert result == {"ok": False}
    assert out == b'"ok": false}}'


def test_plain_and_empty_strings() -> None:
    assert values(
        scripted(text("john") + [0x22]), {"s": "string"}
    )[0] == {"s": "john"}
    assert values(scripted([0x22]), {"s": "string"})[0] == {"s": ""}


def test_two_strings_in_a_row() -> None:
    decoder = scripted(text("ab") + [300] + text("cd") + [301])
    result, out = values(decoder, {"s1": "string", "s2": "string"})
    assert result == {"s1": "ab", "s2": "cd"}
    assert out == b'"s1": "ab", "s2": "cd"}}'


def test_escaped_backslash_gives_one_backslash() -> None:
    decoder = scripted([302] + text("d+") + [0x22])
    assert values(decoder, {"r": "string"})[0] == {"r": "\\d+"}


def test_utf8_characters() -> None:
    decoder = scripted(text("caf") + [0xC3, 0xA9, 0x22])
    assert values(decoder, {"s": "string"})[0] == {"s": "café"}
    decoder = scripted([0xF0, 0x9F, 0x98, 0x80, 0x22])
    assert values(decoder, {"s": "string"})[0] == {"s": "\U0001f600"}


def test_string_cannot_close_inside_a_character() -> None:
    decoder = scripted([0xC3, 0x22, 0x22])
    result, out = values(decoder, {"s": "string"})
    assert isinstance(result["s"], str)
    json.loads(PREFIX + out)


def test_string_limit() -> None:
    with pytest.raises(ValueError):
        values(scripted(text("aaaaaaaaaa")), {"s": "string"}, limit=3)


def test_output_is_always_valid_json() -> None:
    spec = {"n": "integer", "x": "number", "ok": "boolean", "s": "string"}
    successes = 0
    for seed in range(40):
        decoder = random_model(seed)
        try:
            result, out = values(decoder, spec)
        except ValueError:
            continue
        successes += 1
        parsed = json.loads(PREFIX + out)
        assert parsed["parameters"] == result
        assert isinstance(result["n"], int)
        assert isinstance(result["x"], float)
        assert isinstance(result["ok"], bool)
        assert isinstance(result["s"], str)
    assert successes > 0
