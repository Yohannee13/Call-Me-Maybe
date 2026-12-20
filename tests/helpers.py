"""Fake model and small builders shared by the tests."""

import numpy as np

from src.decoder import Decoder
from src.models import FunctionDef
from src.vocabulary import Vocabulary

TOKENS: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
TOKENS.update(
    {
        300: b'", "',
        301: b'"}',
        302: b"\\\\",
        303: b"26",
        304: b"5,",
        305: b"}}",
        306: b'",',
        307: b"3.",
        308: b"-",
    }
)
SIZE = 400
PREFIX = b'{"name": "f", "parameters": {'


def text(value: str) -> list[int]:
    """Token IDs writing a text one byte at a time."""
    return list(value.encode())


def function(name: str, /, **kinds: str) -> FunctionDef:
    """Build a function definition from parameter types."""
    return FunctionDef.model_validate(
        {
            "name": name,
            "description": "test",
            "parameters": {key: {"type": kind} for key, kind in kinds.items()},
        }
    )


def scripted(wish: list[int]) -> Decoder:
    """Decoder whose model prefers the given tokens, one per call."""
    calls = {"count": 0}

    def logits(ids: list[int]) -> list[float]:
        scores = [0.0] * SIZE
        if calls["count"] < len(wish):
            scores[wish[calls["count"]]] = 10.0
        calls["count"] += 1
        return scores

    return Decoder(
        vocabulary=Vocabulary(tokens=TOKENS),
        logits=logits,
        encode=lambda value: list(value.encode()),
    )


def random_model(seed: int) -> Decoder:
    """Decoder whose model gives random scores."""
    rng = np.random.default_rng(seed)

    def logits(ids: list[int]) -> list[float]:
        return [float(x) for x in rng.random(SIZE)]

    return Decoder(
        vocabulary=Vocabulary(tokens=TOKENS),
        logits=logits,
        encode=lambda value: list(value.encode()),
    )


def written(ids: list[int]) -> bytes:
    """Bytes written by a list of token IDs."""
    return b"".join(TOKENS[token_id] for token_id in ids)
