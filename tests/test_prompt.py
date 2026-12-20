"""Tests of the text shown to the model."""

import pytest

from src.prompt import CALL_START, STYLES, build_context
from tests.helpers import function
from tools.evaluate import HELD_OUT, PROVIDED, run_function, same

FUNCTIONS = [
    function("fn_add", a="number", b="number"),
    function("fn_greet", name="string"),
]


@pytest.mark.parametrize("style", STYLES)
def test_every_style(style: str) -> None:
    context = build_context(FUNCTIONS, 'Add "2" and 3', style)
    assert context.endswith(CALL_START)
    assert "fn_add(a: number, b: number)" in context
    assert "fn_greet(name: string)" in context
    assert "Add" in context


def test_chat_layout() -> None:
    context = build_context(FUNCTIONS, "hello", "chat")
    order = [
        context.index(marker)
        for marker in (
            "<|im_start|>system",
            "<|im_start|>user",
            "<|im_start|>assistant",
        )
    ]
    assert order == sorted(order)
    assert "<think>" in context
    assert "Examples" not in context
    assert "Examples" in build_context(FUNCTIONS, "hello", "chat_examples")


def test_unknown_style() -> None:
    with pytest.raises(ValueError):
        build_context(FUNCTIONS, "x", "nope")


def test_reference_calls_give_expected_results() -> None:
    results = [run_function(name, params) for _, name, params in PROVIDED]
    assert results[:2] == [5.0, 610.0]
    assert results[4:6] == ["olleh", "dlrow"]
    assert results[8] == "Hello NUMBERS I'm NUMBERS years old"
    assert results[9] == "Pr*gr*mm*ng *s f*n"
    assert results[10] == "The dog sat on the mat with another dog"
    assert all(
        run_function(name, params) is not None
        for _, name, params in HELD_OUT)
    assert same(1.0, 1.0 + 1e-12)
