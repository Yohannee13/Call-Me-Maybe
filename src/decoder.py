"""Constrained decoding: only let the model write valid output."""

import json
from collections.abc import Callable

import numpy as np
from pydantic import BaseModel

from src.vocabulary import Vocabulary


class Decoder(BaseModel):
    """Generate parts of a function call under constraints.

    Attributes:
        vocabulary: Bytes written by each token ID.
        logits: returns the next token scores for a list of token IDs.
        encode: Turns a text into token IDs.
    """

    vocabulary: Vocabulary
    logits: Callable[[list[int]], list[float]]
    encode: Callable[[str], list[int]]

    def _best_token(self, ids: list[int], valid: set[bytes]) -> int:
        """Pick the highest scoring token among the valid ones.

        Args:
            ids: tokens read and written so far.
            valid: byte strings a token is allowed to write.

        Returns:
            The chosen token ID.

        Raises:
            ValueError: If no token is allowed.
        """
        scores = np.asarray(self.logits(ids), dtype=np.float64)
        allowed = [
            token_id
            for token_id, raw in self.vocabulary.tokens.items()
            if raw in valid and token_id < len(scores)
        ]
        if not allowed:
            raise ValueError("no token can continue this output")
        masked = np.full(len(scores), -np.inf)
        masked[allowed] = scores[allowed]
        return int(np.argmax(masked))

    def choose_name(self, ids: list[int], names: list[str]) -> str:
        """Let the model write one of the function names.

        Args:
            ids: Context tokens. The generated name and the syntax that
                follows it are appended to this list.
            names: declared function names.

        Returns:
            The chosen name.
        """
        closed = {
            name: json.dumps(name, ensure_ascii=False)[1:].encode()
            for name in names
        }
        targets = [end + b', "parameters": {' for end in closed.values()]
        written = b""
        while not any(written.startswith(end) for end in closed.values()):
            start = len(written)
            valid = {
                target[start:stop]
                for target in targets
                if target.startswith(written)
                for stop in range(start + 1, len(target) + 1)
            }
            token_id = self._best_token(ids, valid)
            ids.append(token_id)
            written += self.vocabulary.tokens[token_id]
        chosen = next(
            name for name, end in closed.items() if written.startswith(end)
        )
        target = closed[chosen] + b', "parameters": {'
        ids.extend(self.encode(target[len(written):].decode()))
        return chosen
