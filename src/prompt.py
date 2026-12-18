"""Build the text the model reads before generating a call."""

import json

from src.models import FunctionDef


def build_context(functions: list[FunctionDef], request: str) -> str:
    """Describe the functioons and the request.

    Args:
        functions: Functions the model can choose from
        request: Natural language request.

    Returns:
        A text ending where the function name must be written.
    """
    lines = ["Functions:"]
    for function in functions:
        parameters = ", ".join(
            f"{name}: {spec.type}"
            for name, spec in function.parameters.items()
        )
        lines.append(
            f"- {function.name}({parameters}): "
            f"{json.dumps(function.description, ensure_ascii=False)}"
        )
    lines.append(f"Request: {json.dumps(request, ensure_ascii=False)}")
    lines.append('Call: {"name": "')
    return "\n".join(lines)
