"""Table giving the bytes written by each token ID."""

from pathlib import Path

from pydantic import BaseModel, TypeAdapter, ValidationError

from src.loader import read_json


class Vocabulary(BaseModel):
    """Bytes of every token listed in the Vocabulary file.

    Attributes:
        tokens: Bytes written by each token ID. Bytes are kept rather than
            text because one token can hold only part of a character
    """

    tokens: dict[int, bytes]


def _byte_characters() -> dict[str, int]:
    """Rebuild the byte-level alphabet used in vocab.json.

    Printable bytes are written as themselves. The other bytes are written
    as the characters starting at code point 256, in increasing order.

    Returns:
        The byte value of each of the 256 characters.
    """
    printable = {*range(33, 127), *range(161, 173), *range(174, 256)}
    characters: dict[str, int] = {}
    shifted = 0
    for byte in range(256):
        if byte in printable:
            characters[chr(byte)] = byte
        else:
            characters[chr(256 + shifted)] = byte
            shifted += 1
    return characters


def load_vocabulary(path: Path) -> Vocabulary:
    """Load a vocab.json file.

    Args:
        path: File mapping each token string to its ID.

    Returns:
        The vocabulary indexed by token ID.

    Raises:
        ValueError: If the file is unusable.
    """
    data = read_json(path)
    try:
        entries = TypeAdapter(dict[str, int]).validate_python(data)
    except ValidationError as error:
        raise ValueError(f"{path} is not a token to ID mapping") from error
    characters = _byte_characters()
    tokens = {
        token_id: bytes(characters[char] for char in token)
        for token, token_id in entries.items()
        if all(char in characters for char in token)
    }
    if not tokens:
        raise ValueError(f"{path} contains no usable token")
    return Vocabulary(tokens=tokens)
