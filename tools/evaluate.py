"""Compare prompt styles by running the calls they produce."""

import math
import re
import sys
import time
from pathlib import Path

from src.decoder import ParamValue
from src.loader import load_functions
from src.pipeline import build_decoder, generate_call
from src.prompt import STYLES

Case = tuple[str, str, dict[str, ParamValue]]

PROVIDED: list[Case] = [
    ("What is the sum of 2 and 3?", "fn_add_numbers", {"a": 2, "b": 3}),
    ("What is the sum of 265 and 345?",
        "fn_add_numbers", {"a": 265, "b": 345}),
    ("Greet shrek", "fn_greet", {"name": "shrek"}),
    ("Greet john", "fn_greet", {"name": "john"}),
    ("Reverse the string 'hello'", "fn_reverse_string", {"s": "hello"}),
    ("Reverse the string 'world'", "fn_reverse_string", {"s": "world"}),
    ("What is the square root of 16?", "fn_get_square_root", {"a": 16}),
    ("Calculate the square root of 144", "fn_get_square_root", {"a": 144}),
    (
        'Replace all numbers in "Hello 34 I\'m 233 years old" with NUMBERS',
        "fn_substitute_string_with_regex",
        {
            "source_string": "Hello 34 I'm 233 years old",
            "regex": r"\d+",
            "replacement": "NUMBERS",
        },
    ),
    (
        "Replace all vowels in 'Programming is fun' with asterisks",
        "fn_substitute_string_with_regex",
        {
            "source_string": "Programming is fun",
            "regex": "[aeiouAEIOU]",
            "replacement": "*",
        },
    ),
    (
        "Substitute the word 'cat' with 'dog' in "
        "'The cat sat on the mat with another cat'",
        "fn_substitute_string_with_regex",
        {
            "source_string": "The cat sat on the mat with another cat",
            "regex": "cat",
            "replacement": "dog",
        },
    ),
]

HELD_OUT: list[Case] = [
    ("Add 17 and -4", "fn_add_numbers", {"a": 17, "b": -4}),
    ("What is 1.5 plus 2.25?", "fn_add_numbers", {"a": 1.5, "b": 2.25}),
    ("Say hello to Alice", "fn_greet", {"name": "Alice"}),
    ("Reverse the word 'stressed'", "fn_reverse_string", {"s": "stressed"}),
    ("Compute the square root of 81", "fn_get_square_root", {"a": 81}),
    (
        'In "a1b22c333" replace every digit sequence with #',
        "fn_substitute_string_with_regex",
        {"source_string": "a1b22c333", "regex": r"\d+", "replacement": "#"},
    ),
    (
        "Replace the letter 'e' with 'E' in 'excellent news'",
        "fn_substitute_string_with_regex",
        {"source_string": "excellent news", "regex": "e", "replacement": "E"},
    ),
    (
        "Remove all spaces from 'a b c'",
        "fn_substitute_string_with_regex",
        {"source_string": "a b c", "regex": " ", "replacement": ""},
    ),
    (
        'Replace the word "red" with "blue" in "red car red house"',
        "fn_substitute_string_with_regex",
        {"source_string": "red car red house",
            "regex": "red", "replacement": "blue"},
    ),
]


def run_function(name: str, parameters: dict[str, ParamValue]) -> object:
    """Execute a call, to compare what two calls would produce.

    Args:
        name: Function name.
        parameters: Argument values.

    Returns:
        The result of the function.

    Raises:
        ValueError: If the function is not known.
    """
    if name == "fn_add_numbers":
        return float(parameters["a"]) + float(parameters["b"])
    if name == "fn_greet":
        return str(parameters["name"])
    if name == "fn_reverse_string":
        return str(parameters["s"])[::-1]
    if name == "fn_get_square_root":
        return math.sqrt(float(parameters["a"]))
    if name == "fn_substitute_string_with_regex":
        return re.sub(
            str(parameters["regex"]),
            str(parameters["replacement"]),
            str(parameters["source_string"]),
        )
    raise ValueError(f"unknown function {name}")


def same(first: object, second: object) -> bool:
    """Compare two results, allowing tiny float differences."""
    if isinstance(first, float) and isinstance(second, float):
        return math.isclose(first, second)
    return first == second


def main() -> int:
    """Run every style on every case and print a summary.

    Returns:
        The process exit status.
    """
    try:
        functions = load_functions(
            Path("data/input/functions_definition.json"))
        decoder = build_decoder()
        styles = sys.argv[1:] or list(STYLES)
        print(
            "chat markers are single tokens:",
            len(decoder.encode("<|im_start|>")) == 1
        )
        summary = []
        for style in styles:
            start = time.monotonic()
            passed = {"provided": 0, "held out": 0}
            for group, cases in (
                    ("provided", PROVIDED), ("held out", HELD_OUT)):
                for prompt, name, reference in cases:
                    try:
                        call = generate_call(decoder, functions, prompt, style)
                        good = call.name == name and same(
                            run_function(call.name, call.parameters),
                            run_function(name, reference),
                        )
                        shown = f"{call.name} {call.parameters}"
                    except Exception as error:
                        good, shown = False, f"error: {error}"
                    passed[group] += good
                    print(
                        f"[{style}] {'ok  ' if good else 'FAIL'} "
                        f"{prompt!r} -> {shown}"
                    )
            seconds = time.monotonic() - start
            summary.append(
                f"{style}: provided {passed['provided']}/{len(PROVIDED)}, "
                f"held out {passed['held out']}/{len(HELD_OUT)}, "
                f"{seconds:.0f} s"
            )
        print()
        print("\n".join(summary))
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
