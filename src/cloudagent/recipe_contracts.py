"""Recipe identities shared by execution, memory and validation adapters."""
from typing import Annotated, Literal

from pydantic import Field, StrictStr

from .contracts import Contract

Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class RecipeReference(Contract):
    kind: Literal["recipe-reference/1"] = "recipe-reference/1"
    format: str = Field(min_length=1, max_length=200)
    recipe_hash: Hash


CheckText = Annotated[StrictStr, Field(min_length=1, max_length=1000)]


class RecipeCheckDescription(Contract):
    """Application-owned public meaning of a check, not private test labels.

    Assertions describe what a passing check establishes on its tested inputs.
    They do not establish universal validity, user consent or future success.
    The adapter must keep private evaluator answers out of this description.
    """
    kind: Literal["recipe-check-description/1"] = "recipe-check-description/1"
    contract_hash: Hash
    assertions: list[CheckText] = Field(min_length=1, max_length=16)
    not_established: list[CheckText] = Field(min_length=1, max_length=16)


class RecipeCheckContext(Contract):
    kind: Literal["recipe-check-context/1"] = "recipe-check-context/1"
    description: RecipeCheckDescription | None = None
