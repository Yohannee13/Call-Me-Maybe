"""Show the function chosen by the model for each prompt."""

import sys
from pathlib import Path

from llm_sdk import Small_LLM_Model

from src.decoder import Decoder
from src.loader import load_functions, load_prompts
from src.prompt import build_context
from src.vocabulary import load_vocabulary


def main() -> int:
    """Choose a function name for every provided prompt.

    Returns:
        The process exit status.
    """
    try:
        functions = load_functions(
            Path("data/input/functions_definition.json"))
        prompts = load_prompts(Path("data/input/function_calling_tests.json"))
        model = Small_LLM_Model()

        def encode(text: str) -> list[int]:
            """Encode a text as a flat list of token IDs."""
            return [int(i) for i in model.encode(text).tolist()[0]]

        decoder = Decoder(
            vocabulary=load_vocabulary(Path(model.get_path_to_vocab_file())),
            logits=model.get_logits_from_input_ids,
            encode=encode,
        )
        names = [function.name for function in functions]
        for item in prompts:
            ids = encode(build_context(functions, item.prompt))
            print(f"{item.prompt!r} -> {decoder.choose_name(ids, names)}")
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
