"""Data models of the input and output file."""

from typing import Literal

from pydantic import BaseModel, Field, JsonValue, ConfigDict
from pydantic import StrictBool, StrictFloat, StrictInt, StrictStr

ParamType = Literal["number", "integer", "string", "boolean"]


class ParameterSpec(BaseModel):
    """Type of one function parameter.

    Attributes:
        type: The type of the parameter.
    """
    model_config = ConfigDict(extra="forbid")

    type: ParamType


class FunctionDef(BaseModel):
    """One function the model can call.

    Attributes:
        name: The function's name.
        description: The function's purpose.
        parameters: The function's arguments.
        returns: The function's return value.
    """
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, ParameterSpec]
    returns: dict[str, JsonValue] | None = None


class TestPrompt(BaseModel):
    """One natural language request.

    Attributes:
        prompt: The request to be sent to the model.
    """
    model_config = ConfigDict(extra="forbid")

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the output file.

    Attributes:
        prompt: The request sent to the model.
        name: The chosen function's name.
        parameters: The arguments took and used by the function.
    """
    prompt: str
    name: str
    parameters: dict[str, StrictBool | StrictFloat | StrictInt | StrictStr]
