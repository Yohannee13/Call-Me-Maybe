"""Show the function and the values chosen for each prompt."""

import sys
from pathlib import Path

from llm_sdk import Small_LLM_Model

from src.decoder import Decoder
from src.loader import load_functions, load_prompts
from src.prompt import build_context
from src.vocabulary import load_vocabulary


def main() -> int:
    """Run the decoder on every provided prompt.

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
        by_name = {function.name: function for function in functions}
        for item in prompts:
            ids = encode(build_context(functions, item.prompt))
            name = decoder.choose_name(ids, list(by_name))
            try:
                limit = len(encode(item.prompt)) + 16
                values = decoder.fill_parameters(ids, by_name[name], limit)
                print(f"{item.prompt!r} -> {name} {values}")
            except ValueError as error:
                print(f"{item.prompt!r} -> {name} ({error})")
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
