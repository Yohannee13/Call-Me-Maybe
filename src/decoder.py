"""Constrained decoding: only let the model write valid output."""

import json
import re
from collections.abc import Callable
from typing import Any

import numpy as np
from pydantic import BaseModel, PrivateAttr

from src.models import FunctionDef, ParamType
from src.vocabulary import Vocabulary

ParamValue = bool | int | float | str

_NUMBER_BYTES = frozenset(b"-0123456789.")
_PARTIAL_NUMBER = re.compile(rb"-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?)?")
_FULL_NUMBER = re.compile(rb"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_PARTIAL_INTEGER = re.compile(rb"-?(?:0|[1-9][0-9]*)?")
_FULL_INTEGER = re.compile(rb"-?(?:0|[1-9][0-9]*)")
MAX_NUMBER_TOKENS = 32

# Parser state while a string is written: pending backslash, number of
# continuation bytes still expected, and the range of the next one.
StringState = tuple[bool, int, int, int]
CLEAN: StringState = (False, 0, 0x80, 0xBF)
# What a token can do inside a string: its new state, the content it adds,
# and the bytes after the closing quote (None if the string stays open).
StringStep = tuple[StringState, bytes, bytes | None]

_ESCAPES = frozenset(b'"\\/bfnrt')
_UTF8_LEADS: dict[int, tuple[int, int, int]] = {
    **{byte: (1, 0x80, 0xBF) for byte in range(0xC2, 0xE0)},
    0xE0: (2, 0xA0, 0xBF),
    **{byte: (2, 0x80, 0xBF) for byte in range(0xE1, 0xED)},
    0xED: (2, 0x80, 0x9F),
    0xEE: (2, 0x80, 0xBF),
    0xEF: (2, 0x80, 0xBF),
    0xF0: (3, 0x90, 0xBF),
    **{byte: (3, 0x80, 0xBF) for byte in range(0xF1, 0xF4)},
    0xF4: (3, 0x80, 0x8F),
}


def _walk(raw: bytes, state: StringState) -> StringStep | None:
    """Follow the bytes of a token inside a JSON string.

    Args:
        raw: Bytes written by the token.
        state: Parser state before the token.

    Returns:
        The new state, the content added and the bytes after the closing quote,
        or None it the token would make the string invalid.
    """
    backslash, pending, low, high = state
    for index, byte in enumerate(raw):
        if backslash:
            if byte not in _ESCAPES:
                return None
            backslash = False
        elif pending:
            if not low <= byte <= high:
                return None
            pending -= 1
            low, high = 0x80, 0xBF
        elif byte == 0x22:  # "
            return CLEAN, raw[:index], raw[index + 1:]
        elif byte == 0x5c:  # \
            backslash = True
        elif byte < 0x20:  # " "
            return None
        elif byte >= 0x80:
            lead = _UTF8_LEADS.get(byte)
            if lead is None:
                return None
            pending, low, high = lead
    return (backslash, pending, low, high), raw, None


def _numeric_tokens(vocabulary: Vocabulary) -> list[tuple[int, bytes, bytes]]:
    """List the tokens that can appear while writing a number.

    Args:
        vocabulary: Bytes written by each token ID.

    Returns:
        For each usable token: its ID, its number part (digits, -, .)
        and its tail (what starts at the first comma or brace).
    """
    result: list[tuple[int, bytes, bytes]] = []
    for token_id, raw in vocabulary.tokens.items():
        cut = len(raw)
        for index, byte in enumerate(raw):
            if byte in b",}":
                cut = index
                break
        head, tail = raw[:cut], raw[cut:]
        if raw and all(byte in _NUMBER_BYTES for byte in head):
            result.append((token_id, head, tail))
    return result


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
    _numeric: list[tuple[int, bytes, bytes]] = PrivateAttr(
        default_factory=list)
    _from_clean: dict[int, StringStep] = PrivateAttr(
        default_factory=dict
    )

    def model_post_init(self, __context: Any) -> None:
        """Prepare the number and string tokens once."""
        self._numeric = _numeric_tokens(self.vocabulary)
        self._from_clean = self._string_steps(CLEAN)

    def _string_steps(self, state: StringState) -> dict[int, StringStep]:
        """List what every token can do inside a string.

        Args:
            state: Parser state before the token.

        Returns:
            The step of each token that keep the string valid.
        """
        steps: dict[int, StringStep] = {}
        for token_id, raw in self.vocabulary.tokens.items():
            step = _walk(raw, state) if raw else None
            if step is not None:
                steps[token_id] = step
        return steps

    def _pick(self, ids: list[int], allowed: list[int]) -> int:
        """Pick the highest scoring token among the valid ones.

        Args:
            ids: tokens read and written so far.
            allowed: byte strings a token is allowed to write.

        Returns:
            The chosen token ID.

        Raises:
            ValueError: If no token is allowed.
        """
        scores = np.asarray(self.logits(ids), dtype=np.float64)
        allowed = [token_id for token_id in allowed if token_id < len(scores)]
        if not allowed:
            raise ValueError("no token can continue this output")
        masked = np.full(len(scores), -np.inf)
        masked[allowed] = scores[allowed]
        return int(np.argmax(masked))

    def _choose_literal(
        self, ids: list[int], ends: list[bytes], after: bytes
    ) -> bytes:
        """Let the model write one of several fixed texts.

        Args:
            ids: Context tokens. The chosen text and the start of the syntax
                that follows it are appended.
            ends: Texts the model may write.
            after: syntax that must follow the chosen text.

        Returns:
            The text that was chosen.
        """
        targets = [end + after for end in ends]
        written = b""
        while not any(written.startswith(end) for end in ends):
            start = len(written)
            valid = {
                target[start:stop]
                for target in targets
                if target.startswith(written)
                for stop in range(start + 1, len(target) + 1)
            }
            allowed = [
                token_id
                for token_id, raw in self.vocabulary.tokens.items()
                if raw in valid
            ]
            best_token_id = self._pick(ids, allowed)
            ids.append(best_token_id)
            written += self.vocabulary.tokens[best_token_id]
        chosen = next(end for end in ends if written.startswith(end))
        rest = (chosen + after)[len(written):]
        ids.extend(self.encode(rest.decode()))
        return chosen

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
        end = self._choose_literal(
            ids, list(closed.values()), b', "parameters": {')
        return next(name for name, value in closed.items() if value == end)

    def _choose_number(
        self, ids: list[int], is_integer: bool, after: bytes
    ) -> bytes:
        """Let the model write a number.

        Args:
            ids: Context tokens. The number and the start of the syntax
                that follows it are appended.
            is_integer: True if no fractional part is allowed.
            after: Syntax that must follow the number.

        Returns:
            The text of the number.

        Raises:
            ValueError: If the number is too long.
        """
        partial = _PARTIAL_INTEGER if is_integer else _PARTIAL_NUMBER
        full = _FULL_INTEGER if is_integer else _FULL_NUMBER
        written = b""
        for _ in range(MAX_NUMBER_TOKENS):
            allowed = []
            for token_id, head, tail in self._numeric:
                text = written + head
                if not partial.fullmatch(text):
                    continue
                if (
                    tail
                    and not (
                        full.fullmatch(text) and after.startswith(tail)
                        )
                ):
                    continue
                allowed.append(token_id)
            best_token_id = self._pick(ids, allowed)
            ids.append(best_token_id)
            _, head, tail = next(
                item for item in self._numeric if item[0] == best_token_id
            )
            written += head
            if tail:
                ids.extend(self.encode(after[len(tail):].decode()))
                return written
        raise ValueError("number is too long")

    def _choose_string(
        self, ids: list[int], after: bytes, str_limit: int
    ) -> str:
        """Let the model write the content of a string.

        Args:
            ids: Context tokens, ending right after the opening quote.
                The content, the closing quote and the start of the syntax
                that follows are appended.
            after: Syntax that must follow the closing quote.
            str_limit: Maximum number of tokens of a string.

        Returns:
            The decoded string.

        Raises:
            ValueError: If the string is too long.
        """
        written = b""
        state = CLEAN
        for _ in range(str_limit):
            steps = (
                self._from_clean if state == CLEAN
                else self._string_steps(state)
            )
            allowed = [
                token_id
                for token_id, (_, _, tail) in steps.items()
                if tail is None or after.startswith(tail)
            ]
            best_token_id = self._pick(ids, allowed)
            ids.append(best_token_id)
            state, content, tail = steps[best_token_id]
            written += content
            if tail is not None:
                ids.extend(self.encode(after[len(tail):].decode()))
                text = json.loads(b'"' + written + b'"')
                assert isinstance(text, str)
                return text
        raise ValueError("string is too long")

    def _value(
        self, ids: list[int], kind: ParamType, after: bytes, str_limit: int
    ) -> ParamValue:
        """Let the model write one value.

        Args:
            ids: Context tokens.
            kind: Declared type of the value.
            after: Syntax that must follow the value.
            str_limit: Maximum number of tokens of a string value

        Returns:
            The value.
        """
        if kind == "number":
            return float(self._choose_number(ids, False, after))
        if kind == "integer":
            return int(self._choose_number(ids, True, after))
        if kind == "boolean":
            end = self._choose_literal(ids, [b"true", b"false"], after)
            return end == b"true"
        if kind == "string":
            return self._choose_string(ids, after, str_limit)
        raise ValueError(
            "Types other than number, integer, "
            "boolean and string not supported yet")

    def fill_parameters(
        self, ids: list[int], function: FunctionDef, str_limit: int
    ) -> dict[str, ParamValue]:
        """Write all the parameters of a function.

        Args:
            ids: Context tokens, ending right after the
                opening brace of parameters.
            function: The chosen function.
            str_limit: Maximum number of tokens in a string.

        Returns:
            The value of each parameter.
        """
        keys = list(function.parameters)
        if not keys:
            ids.extend(self.encode("}}"))
            return {}

        def opening(key: str) -> str:
            """Write a key, its colon and the quote if it's a string value."""
            quote = '"' if function.parameters[key].type == "string" else ""
            return f"{json.dumps(key, ensure_ascii=False)}:{quote}"

        ids.extend(self.encode(opening(keys[0])))
        values: dict[str, ParamValue] = {}
        for index, key in enumerate(keys):
            if index + 1 < len(keys):
                after = f", {opening(keys[index + 1])}".encode()
            else:
                after = b"}}"
            values[key] = self._value(
                ids, function.parameters[key].type, after, str_limit)
        return values
