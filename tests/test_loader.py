"""Tests of the input file loading."""

import json
from pathlib import Path

import pytest

from src.loader import load_functions, load_prompts
from src.vocabulary import load_vocabulary

GOOD = [
    {
        "name": "fn_a",
        "description": "d",
        "parameters": {"x": {"type": "number"}},
        "returns": {"type": "number"},
    }
]


def save(path: Path, content: object) -> Path:
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_valid_functions(tmp_path: Path) -> None:
    functions = load_functions(save(tmp_path / "f.json", GOOD))
    assert functions[0].name == "fn_a"
    assert functions[0].parameters["x"].type == "number"


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot read"):
        load_functions(tmp_path / "nope.json")


def test_directory_instead_of_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot read"):
        load_prompts(tmp_path)


def test_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('[{"prompt": "a",}]', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_prompts(path)


def test_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / "bin.json"
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="UTF-8"):
        load_prompts(path)


def test_wrong_structure(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="wrong structure"):
        load_prompts(save(tmp_path / "p.json", [{"prompt": 5}]))
    with pytest.raises(ValueError, match="wrong structure"):
        load_prompts(save(tmp_path / "q.json", {"prompt": "a"}))


def test_unknown_parameter_type(tmp_path: Path) -> None:
    bad = [{**GOOD[0], "parameters": {"x": {"type": "array"}}}]
    with pytest.raises(ValueError, match="wrong structure"):
        load_functions(save(tmp_path / "f.json", bad))


def test_no_function_and_duplicates(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no function"):
        load_functions(save(tmp_path / "e.json", []))
    with pytest.raises(ValueError, match="twice"):
        load_functions(save(tmp_path / "d.json", GOOD + GOOD))


def test_empty_prompt_list_is_allowed(tmp_path: Path) -> None:
    assert load_prompts(save(tmp_path / "p.json", [])) == []


def test_vocabulary_byte_alphabet(tmp_path: Path) -> None:
    path = save(tmp_path / "v.json", {"Ġsum": 0, "Ċ": 1, "Ã©": 2, "a": 3})
    tokens = load_vocabulary(path).tokens
    assert tokens == {0: b" sum", 1: b"\n", 2: "é".encode(), 3: b"a"}
    with pytest.raises(ValueError):
        load_vocabulary(save(tmp_path / "w.json", ["a"]))
