"""Run the whole program: read, generate, validate and write."""

import json
import os
import sys
import time

from pathlib import Path

from src.cli import Arguments
from src.decoder import Decoder
from src.loader import load_functions, load_prompts
from src.models import FunctionCall, FunctionDef
from src.prompt import DEFAULT_STYLE, build_context
from src.vocabulary import load_vocabulary

EXTRA_STRING_TOKENS = 16


def build_decoder() -> Decoder:
    """Load the language model and wrap it in a decoder.

    Returns:
        A decoder using the default model of the SDK.
    """
    from llm_sdk import Small_LLM_Model

    model = Small_LLM_Model()

    def encode(text: str) -> list[int]:
        """Encode a text as a flat list of token IDs."""
        return [int(i) for i in model.encode(text).tolist()[0]]

    return Decoder(
        vocabulary=load_vocabulary(Path(
            model.get_path_to_vocab_file()
        )),
        logits=model.get_logits_from_input_ids,
        encode=encode,
    )


def generate_call(
    decoder: Decoder, functions: list[FunctionDef], prompt: str,
    style: str = DEFAULT_STYLE
) -> FunctionCall:
    """Turn one request into a function call.

    Args:
        decoder: Constrained decoder.
        functions: Functions the model can choose from.
        prompt: Natural language request.

    Returns:
        The validated function call.

    Raises:
        ValueError: If no valid call could be produced.
    """
    by_name = {function.name: function for function in functions}
    ids = decoder.encode(build_context(functions, prompt, style))
    name = decoder.choose_name(ids, list(by_name))
    str_limit = len(decoder.encode(prompt)) + EXTRA_STRING_TOKENS
    values = decoder.fill_parameters(ids, by_name[name], str_limit)
    return FunctionCall(prompt=prompt, name=name, parameters=values)


def write_results(path: Path, calls: list[FunctionCall]) -> None:
    """Write the results as a JSON array.

    Args:
        path: Output file. Missing folders are created.
        calls: Function calls to save.

    Raises:
        ValueError: If the file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(
                [call.model_dump() for call in calls],
                file, indent=2, ensure_ascii=False
            )
            file.write("\n")
    except OSError as error:
        raise ValueError(f"cannot write {path}: {error.strerror}") from error


def run(arguments: Arguments) -> int:
    """Process every prompt and write the output file.

    Args:
        arguments: Paths given on the command line.

    Returns:
        The process exit status.
    """
    functions = load_functions(arguments.functions_definition)
    prompts = load_prompts(arguments.input)
    decoder = build_decoder()
    calls: list[FunctionCall] = []
    start = time.monotonic()
    for index, item in enumerate(prompts, 1):
        label = f"[{index}/{len(prompts)}]"
        try:
            call = generate_call(decoder, functions, item.prompt)
            calls.append(call)
            write_results(arguments.output, calls)
            print(f"{label} {call.name} {call.parameters}")
        except ValueError as error:
            call_error = FunctionCall(prompt="Error", name="", parameters={})
            calls.append(call_error)
            print(f"{label}: {error}", file=sys.stderr)
    seconds = time.monotonic() - start
    print(
        f"{len(calls)}/{len(prompts)} calls written to "
        f"{arguments.output} in {seconds:.1f} seconds"
    )
    return 0
