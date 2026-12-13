"""Compare the vocabulary table with the SDK's decoder."""

import sys
from pathlib import Path

from llm_sdk import Small_LLM_Model

from src.vocabulary import load_vocabulary


def main() -> int:
    """Decode every token both ways and report the differences.

    Returns:
        0 if all tokens match, 1 otherwise.
    """
    try:
        model = Small_LLM_Model()
        path = Path(model.get_path_to_vocab_file())
        vocabulary = load_vocabulary(path)
        different: list[int] = []
        compared = 0
        for token_id, raw in vocabulary.tokens.items():
            expected = model.decode([token_id])
            if not expected:
                continue
            compared += 1
            if raw.decode("utf-8", errors="replace") != expected:
                different.append(token_id)
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{compared} tokens compared, {len(different)} differ.")
    for token_id in different[:10]:
        print(
            token_id,
            vocabulary.tokens[token_id],
            repr(model.decode([token_id]))
        )
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
