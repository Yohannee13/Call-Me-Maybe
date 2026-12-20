"""Check an output file against the function definitions."""

import json
from collections.abc import Mapping
import sys
from pathlib import Path

from src.loader import load_functions, read_json

KINDS: dict[str, tuple[type, ...]] = {
    "number": (float,),
    "integer": (int,),
    "string": (str,),
    "boolean": (bool,),
}


def check(entry: object, specs: Mapping[str, Mapping[str, str]]) -> list[str]:
    """List the problems of one output entry.

    Args:
        entry: One element of the output array.
        specs: Parameter types of each function.

    Returns:
        A message for each problem found.
    """
    if (
        not isinstance(entry, dict) or set(entry)
            != {"prompt", "name", "parameters"}
    ):
        return ["keys must be exactly prompt, name, parameters"]
    problems: list[str] = []
    if not isinstance(entry["prompt"], str):
        problems.append("prompt is not a string")
    spec = specs.get(entry["name"])
    parameters = entry["parameters"]
    if spec is None:
        return problems + [f"unknown function {entry['name']!r}"]
    if not isinstance(parameters, dict) or set(parameters) != set(spec):
        return problems + ["parameters do not match the definition"]
    for key, kind in spec.items():
        value = parameters[key]
        wrong = (
            isinstance(value, bool)
            and kind != "boolean"
            or not isinstance(value, KINDS[kind])
        )
        if wrong:
            problems.append(f"{key} should be {kind}, got {value!r}")
    return problems


def main() -> int:
    """Validate the files given on the command line.

    Returns:
        0 if the output is valid, 1 otherwise.
    """
    try:
        definition = Path(
            sys.argv[1]
            if len(sys.argv) > 1
            else "data/input/functions_definition.json"
        )
        output = Path(
            sys.argv[2]
            if len(sys.argv) > 2
            else "data/output/function_calling_results.json"
        )
        specs = {
            function.name: {
                key: spec.type
                for key, spec in function.parameters.items()
            }
            for function in load_functions(definition)
        }
        data = read_json(output)
        if not isinstance(data, list):
            raise ValueError("the output must be a JSON array")
        failed = 0
        for index, entry in enumerate(data):
            for problem in check(entry, specs):
                failed += 1
                print(f"entry {index}: {problem}")
    except (ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{len(data)} entries checked, {failed} problems")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
