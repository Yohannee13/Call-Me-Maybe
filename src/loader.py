"""Read and validate input files."""

import json
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from src.models import FunctionDef, TestPrompt


def _read_json(path: Path) -> Any:
    """Read a JSON file.

    Args:
        path: File to read.

    Returns:
        The decoded JSON value.

    Raises:
        ValueError: If the file cannot be read or is not valid JSON.
    """
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
        except OSError as error:
            raise ValueError(f"cannot read {path}: {error.strerror}") from error
        except UnicodeDecodeError as error:
            raise ValueError(f"{path} is not utf-8 text") from error
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid JSON in {path}, line {error.lineno}, "
                f"column {error.colno}: {error.msg}"
            ) from error
        except RecursionError as error:
            raise ValueError(f"JSON in {path} is nested too deeply") from error


def _describe(path: Path, error: ValidationError) -> str:
    """Turn a pydantic error into one readable line.
    
    Args:
        path: File that failed validation.
        error: Error raised by pydantic.

    Returns:
        The location and cause of the first problem.
    """
    first = error.errors()[0]
    where = ".".join(str(part) for part in first["loc"]) or "top level"
    return f"wrong structure in {path} at {where}: {first['msg']}"


def load_functions(path: Path) -> list[FunctionDef]:
    """Load the function definitions.

    Args:
        path: File to read.

    Returns:
        The declared functions.

    Raises:
        ValueError: If the file is unusable, empty or has duplicate names.
    """
    data = _read_json(path)
    try:
        functions = TypeAdapter(list[FunctionDef]).validate_python(data)
    except ValidationError as error:
        raise ValueError(_describe(path, error)) from error
    if not functions:
        raise ValueError(f"{path} declares no function")
    names = [function.name for function in functions]
    if len(names) != len(set(names)):
        raise ValueError(f"{path} declares the same function name twice")
    return functions


def load_prompts(path: Path) -> list[TestPrompt]:
    """Load the prompts.

    Args:
        path: File to read.

    Returns:
        The prompts, possibly none.

    Raises:
        ValueError: if the file is unusable
    """
    data = _read_json(path)
        try:
            return TypeAdapter(list[TestPrompt]).validate_python(data)
        except ValidationError as error:
            raise ValueError(_describe(path, error)) from error
