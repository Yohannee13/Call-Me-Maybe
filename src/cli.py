"""Parsing of the command line arguments of the program."""

import argparse
from pathlib import Path

from pydantic import BaseModel


class Arguments(BaseModel):
    """Paths chosen on the command line.

    Attributes:
        functions_definition: File declaring the available functions.
        input: File listing the prompts to process.
        output: File where the results are written.
    """

    functions_definition: Path
    input: Path
    output: Path


def parse_arguments(argv: list[str] | None = None) -> Arguments:
    """Parse the command line.

    Args:
        argv: Arguments without the program name, or None for sys.argv.

    Returns:
        The validated paths.
    """
    parser = argparse.ArgumentParser(prog="src", allow_abbrev=False)
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calling_results.json",
    )
    return Arguments(**vars(parser.parse_args(args)))
