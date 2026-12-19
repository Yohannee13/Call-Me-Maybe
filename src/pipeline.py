"""Run the whole program: read, generate, validate and write."""

import json

from pathlib import Path

from src.decoder import Decoder
from src.models import FunctionCall, FunctionDef
from src.prompt import build_context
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
    decoder: Decoder, functions: list[FunctionDef], prompt: str
) -> FunctionCall:
    """Turn one request into a function call.

    Args:
        decoder: Constrained decoder.
        functions: Functions the model can choose from.
        prompt: Natural language request.

    Returns:
        The validated function call.
    """
    by_name = {function.name: function for function in functions}
    ids = decoder.encode(build_context(functions, prompt))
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
