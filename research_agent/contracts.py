"""Validate proposed graph decisions before any tool is allowed to run."""

from collections.abc import Mapping, Set
from functools import cache
from typing import Annotated, Literal, Self

from pint import UnitRegistry
from pint.errors import PintError
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from .state import Action, ClarifyAction, FinishAction, ToolAction

type DocumentAccess = Mapping[str, Set[str]]
Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
UnitName = Annotated[
    str,
    StringConstraints(
        max_length=48,
        pattern=r"^(?:1|%|[A-Za-z°µμ]+(?:\^[23])?)(?:[*/][A-Za-z°µμ]+(?:\^[23])?){0,3}$",
    ),
]


class InvalidToolCall(ValueError):
    """A tool request is invalid or cannot be evaluated safely."""


class _Contract(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


class SearchArgs(_Contract):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=5)

    @field_validator("query")
    @classmethod
    def check_query(cls, value: str) -> str:
        # Bound the raw input before stripping so padding cannot bypass the cap.
        if not value.isprintable() or not value.strip():
            raise ValueError("Expected a nonempty, printable query.")
        return value.strip()


class DocumentArgs(_Contract):
    document_id: Identifier
    section_id: Identifier | None = None


class QuantityArgs(_Contract):
    value: FiniteFloat
    unit: UnitName


@cache
def unit_registry() -> UnitRegistry:
    """Share the same unit definitions for validation and calculation."""
    registry = UnitRegistry()
    registry.define("USD = [currency]")
    return registry


class CalculationArgs(_Contract):
    operation: Literal["convert", "add", "subtract", "multiply", "divide"] = "convert"
    input: QuantityArgs
    other: QuantityArgs | None = None
    target: UnitName | None = None

    @model_validator(mode="after")
    def check_operands(self) -> Self:
        if self.operation == "convert":
            if self.target is None or self.other is not None:
                raise ValueError("Conversion requires one input and a target.")
        elif self.other is None:
            raise ValueError("Binary operations require two inputs.")
        elif self.operation == "divide" and self.other.value == 0:
            raise ValueError("Division by zero.")

        # Check dimensions only. The numerical calculation belongs to the tool.
        try:
            unit = unit_registry().Unit
            result = unit(self.input.unit).dimensionality
            if self.other is not None:
                right = unit(self.other.unit).dimensionality
                if self.operation == "multiply":
                    result = result * right
                elif self.operation == "divide":
                    result = result / right
                elif result != right:
                    raise ValueError("Operands must have compatible dimensions.")
            if self.target is not None and result != unit(self.target).dimensionality:
                raise ValueError("Target has incompatible dimensions.")
        except PintError:
            raise ValueError("Unrecognized unit.") from None
        return self


class _ToolCall(_Contract):
    kind: Literal["tool"]


class WebSearch(_ToolCall):
    tool: Literal["web_search"]
    arguments: SearchArgs


class VectorSearch(_ToolCall):
    tool: Literal["vector_search"]
    arguments: SearchArgs


class GetDocument(_ToolCall):
    tool: Literal["get_document"]
    arguments: DocumentArgs


class Calculate(_ToolCall):
    tool: Literal["calculate"]
    arguments: CalculationArgs


type ToolRequest = WebSearch | VectorSearch | GetDocument | Calculate
_REQUEST = TypeAdapter(Annotated[ToolRequest, Field(discriminator="tool")])


def validate_tool_action(
    action: object, *, documents: DocumentAccess | None = None
) -> ToolRequest:
    """Use the application's document permissions, never a model-supplied catalog."""
    try:
        request = _REQUEST.validate_python(action, strict=True)
    except ValidationError as error:
        # Do not put arbitrary model text or field names in logs or retry messages.
        code = error.errors(include_input=False, include_context=False)[0]["type"]
        raise InvalidToolCall(f"Invalid tool request ({code}).") from None

    if isinstance(request, GetDocument):
        args = request.arguments
        sections = documents.get(args.document_id) if documents is not None else None
        if not isinstance(sections, Set) or (
            args.section_id is not None and args.section_id not in sections
        ):
            raise InvalidToolCall("Document or section is not approved.")
    return request


def validate_action(action: object, *, documents: DocumentAccess | None = None) -> Action:
    """Admit exactly one decision and retain only normalized, JSON-compatible fields."""
    if isinstance(action, dict):
        if action == {"kind": "finish"}:
            return FinishAction(kind="finish")
        if action.get("kind") == "clarify":
            question = action.get("question")
            if (
                set(action) != {"kind", "question"}
                or not isinstance(question, str)
                or len(question) > 500
                or not question.isprintable()
                or not question.strip()
            ):
                raise InvalidToolCall("Invalid clarification request.")
            return ClarifyAction(kind="clarify", question=question.strip())

    request = validate_tool_action(action, documents=documents)
    return ToolAction(
        kind="tool",
        tool=request.tool,
        arguments=request.arguments.model_dump(mode="json", exclude_none=True),
    )
