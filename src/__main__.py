"""Entry point: uv run python -m src."""

import sys

from src.cli import parse_arguments
from src.pipeline import run


def main() -> int:
    """Run the program.

    Returns:
        The process exit status.
    """
    try:
        return run(parse_arguments())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
