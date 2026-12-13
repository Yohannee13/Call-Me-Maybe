"""Data models of the input and output file."""

from typing import Literal

from pydantic import BaseModel, Field, JsonValue
from pydantic import StrictBool, StrictFloat, StrictInt, StrictStr

ParamType = Literal["number", "integer", "string", "boolean"]


class ParameterSpec(BaseModel):
    """Type of one function parameter."""

    type: ParamType


class FunctionDef(BaseModel):
    """One function the model can call."""

    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, ParameterSpec]
    returns: dict[str, JsonValue] | None = None


class TestPrompt(BaseModel):
    """One natural language request."""

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the output file."""

    prompt: str
    name: str
    parameters: dict[str, StrictBool | StrictFloat | StrictInt | StrictStr]
