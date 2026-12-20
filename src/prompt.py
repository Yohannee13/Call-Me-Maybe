"""Build the text the model reads before generating a call."""

import json

from src.models import FunctionDef

STYLES = ("plain", "rules", "chat", "chat_examples")
DEFAULT_STYLE = "plain"
CALL_START = '{"name": "'

RULES = (
    "You turn a request into exactly one function call, written as JSON. "
    "Choose the function that fits the request. "
    "Do not answer the request or compute anything: give only the "
    "arguments. Copy numbers and quoted text from the request exactly. "
    "A parameter that holds a regular expression must contain a valid "
    "regular expression for what the request wants to match, and each "
    "backslash in it is written as two backslashes."
)
EXAMPLES = (
    "Request: Multiply 6 and 7\n"
    'Call: {"name": "fn_multiply", "parameters": {"a": 6, "b": 7}}\n'
    'Request: Replace every capital letter in "Hello World" with _\n'
    'Call: {"name": "fn_replace", "parameters": {"text": "Hello World", '
    '"pattern": "[A-Z]", "replacement": "_"}}'
)


def _function_lines(functions: list[FunctionDef]) -> list[str]:
    """Describe each function on one line.

    Args:
        functions: Functions the model can choose from.

    Returns:
        One line per function with its parameters and description.
    """
    lines = []
    for function in functions:
        parameters = ", ".join(
            f"{name}: {spec.type}"
            for name, spec in function.parameters.items()
        )
        lines.append(
            f"- {function.name}({parameters}): {function.description}")
    return lines


def build_context(
    functions: list[FunctionDef], request: str, style: str = DEFAULT_STYLE
) -> str:
    """Describe the functions and the request.

    Args:
        functions: Functions the model can choose from.
        request: Natural language request.
        style: One of STYLES.

    Returns:
        A text ending where the function name must be written.

    Raises:
        ValueError: If the style is unknown.
    """
    if style not in STYLES:
        raise ValueError(f"unknown prompt style {style!r}")
    listing = "\n".join(_function_lines(functions))
    if style in ("plain", "rules"):
        text = (
            f"Functions:\n{listing}\n"
            f"Request: {json.dumps(request, ensure_ascii=False)}\n"
            f"Call: {CALL_START}"
        )
        return f"{RULES}\n\n{text}" if style == "rules" else text
    system = f"{RULES}\n\nFunctions:\n{listing}"
    if style == "chat_examples":
        system += f"\n\nExamples with other functions:\n{EXAMPLES}"
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{CALL_START}"
    )
