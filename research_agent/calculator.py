"""Unit-aware calculations from structured requests, with a record for run state."""

import operator
from math import isfinite

from pint import Quantity as PintQuantity
from pint.errors import PintError

from .contracts import (
    Calculate,
    CalculationArgs,
    InvalidToolCall,
    QuantityArgs,
    unit_registry,
    validate_tool_action,
)
from .state import Calculation, Quantity

_BINARY = {
    "add": ("+", operator.add),
    "subtract": ("-", operator.sub),
    "multiply": ("*", operator.mul),
    "divide": ("/", operator.truediv),
}


def _operand(arg: QuantityArgs, operation: str) -> PintQuantity:
    units = unit_registry()
    quantity = units.Quantity(arg.value, units.Unit(arg.unit))
    if operation in ("multiply", "divide") and quantity.units == units.percent:
        return quantity.to("1")
    return quantity


def _result(value: PintQuantity, args: CalculationArgs) -> Quantity:
    if not isfinite(value.magnitude):
        raise ValueError("Non-finite intermediate result.")

    target = args.target
    if args.operation == "subtract" and value.check("[temperature]"):
        # A temperature difference must never acquire an absolute scale offset.
        target = target or "K"
        if unit_registry().Quantity(0, "K").to(target).magnitude != 0:
            raise ValueError("Expected a temperature interval unit.")

    if target is not None:
        value = value.to(target)
    elif args.operation in ("multiply", "divide"):
        value = value.to_reduced_units()

    if not isfinite(value.magnitude):
        raise ValueError("Non-finite result.")
    if target is None:
        target = _result_unit(value, args.input.unit)
    return Quantity(value=float(value.magnitude), unit=target)


def _result_unit(value: PintQuantity, original: str) -> str:
    """Keep results usable as inputs, even when Pint's symbol is outside our syntax."""
    units = unit_registry()
    if value.units == units.Unit(original):
        return original
    for label in (f"{value.units:~}", str(value.units)):
        name = label.replace(" ", "").replace("**", "^") or "1"
        try:
            QuantityArgs(value=value.magnitude, unit=name)
            if units.Unit(name) == value.units:
                return name
        except (PintError, ValueError):
            continue
    raise ValueError("Supply an explicit, supported target unit.")


def display_number(value: float) -> str:
    """Limit floating-point noise in presentation without rounding stored quantities."""
    return format(value, ".15g")


def _label(quantity: Quantity) -> str:
    number = display_number(quantity["value"])
    return number if quantity["unit"] == "1" else f"{number} {quantity['unit']}"


def calculate(action: object) -> Calculation:
    """Evaluate one validated operation without changing the request or run state."""
    request = validate_tool_action(action)
    if not isinstance(request, Calculate):
        raise InvalidToolCall("Expected a calculate request.")

    return evaluate(request.arguments)


def evaluate(args: CalculationArgs) -> Calculation:
    """Reproduce the arithmetic from validated operands without dispatching a tool."""
    inputs = [Quantity(value=args.input.value, unit=args.input.unit)]
    expression = _label(inputs[0])
    try:
        value = _operand(args.input, args.operation)
        if args.other is not None:
            inputs.append(Quantity(value=args.other.value, unit=args.other.unit))
            symbol, operation = _BINARY[args.operation]
            value = operation(value, _operand(args.other, args.operation))
            expression = f"({expression}) {symbol} ({_label(inputs[1])})"
        result = _result(value, args)
    # Pint raises AttributeError for some logarithmic unit combinations.
    except (ArithmeticError, AttributeError, PintError, ValueError):
        raise InvalidToolCall(
            "Cannot represent this calculation. Check the values and target unit."
        ) from None

    return Calculation(inputs=inputs, formula=f"{expression} = {_label(result)}", result=result)
