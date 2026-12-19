"""Run the whole program: read, generate, validate and write."""

from pathlib import Path

from src.decoder import Decoder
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
