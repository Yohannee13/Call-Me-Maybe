"""Entry point: uv run python -m src."""

import sys

from src.cli import parse_arguments
from src.loader import load_functions, load_prompts


def main() -> int:
    """Run the program.

    Returns:
        The process exit status.
    """
    try:
        arguments = parse_arguments()
        functions = load_functions(arguments.functions_definition)
        prompts = load_prompts(arguments.input)
        print(f"Loaded {len(functions)} functions, {len(prompts)} prompts.")
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
