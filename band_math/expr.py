"""Safe evaluation of band-math expressions over numpy arrays.

Expressions such as ``(nir - red) / (nir + red)`` are parsed with :mod:`ast`
and validated against a strict allowlist of node types, operators, function
names and variable names before any evaluation happens.  ``eval()`` and
``exec()`` are never called on user input, and no attribute access,
subscripting, comprehension, lambda or assignment is permitted, so an
expression cannot reach the interpreter internals (``__import__``,
``().__class__`` and friends are rejected at parse time).
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

__all__ = [
    "ExpressionError",
    "FUNCTIONS",
    "evaluate",
    "expression_variables",
    "parse_expression",
    "safe_eval",
]

#: Largest literal exponent accepted in a ``**`` expression.  Guards against
#: an expression like ``red ** 10000000`` burning CPU or memory.
MAX_EXPONENT = 64


class ExpressionError(ValueError):
    """Raised when an expression is malformed, unsafe, or uses unknown names."""


def _safe_divide(a: Any, b: Any) -> Any:
    """Element-wise division that yields NaN instead of raising or warning."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.true_divide(a, b)


_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: _safe_divide,
    ast.Mod: np.mod,
    ast.Pow: np.power,
    ast.BitAnd: np.logical_and,
    ast.BitOr: np.logical_or,
    ast.BitXor: np.logical_xor,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: np.positive,
    ast.USub: np.negative,
    ast.Invert: np.logical_not,
}

_COMPARE_OPS: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
}


def _log(x: Any) -> Any:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(x)


def _log10(x: Any) -> Any:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log10(x)


def _sqrt(x: Any) -> Any:
    with np.errstate(invalid="ignore"):
        return np.sqrt(x)


#: Allowlisted callables, mapped to ``(implementation, min_args, max_args)``.
FUNCTIONS: dict[str, tuple[Callable[..., Any], int, int]] = {
    "abs": (np.absolute, 1, 1),
    "sqrt": (_sqrt, 1, 1),
    "exp": (np.exp, 1, 1),
    "log": (_log, 1, 1),
    "log10": (_log10, 1, 1),
    "square": (np.square, 1, 1),
    "sign": (np.sign, 1, 1),
    "minimum": (np.minimum, 2, 2),
    "maximum": (np.maximum, 2, 2),
    "power": (np.power, 2, 2),
    "clip": (np.clip, 3, 3),
    "where": (np.where, 3, 3),
}

#: Constants that may be referenced by name inside an expression.
CONSTANTS: dict[str, float] = {"pi": float(np.pi), "e": float(np.e)}

_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    *_BINARY_OPS,
    *_UNARY_OPS,
    *_COMPARE_OPS,
)


def parse_expression(expression: str) -> ast.Expression:
    """Parse ``expression`` and validate every node against the allowlist.

    Args:
        expression: The band-math expression source.

    Returns:
        The validated :class:`ast.Expression` tree.

    Raises:
        ExpressionError: If the expression cannot be parsed or contains any
            construct outside the allowlist.
    """
    if not expression or not expression.strip():
        raise ExpressionError("expression is empty")
    if "\n" in expression.strip():
        raise ExpressionError("expression must be a single line")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"could not parse expression: {exc.msg}") from exc

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ExpressionError(f"{type(node).__name__} is not allowed in band-math expressions")
        if isinstance(node, ast.Constant) and not isinstance(node.value, int | float):
            raise ExpressionError(
                f"only numeric literals are allowed, got {type(node.value).__name__}"
            )
        if isinstance(node, ast.Compare) and len(node.ops) != 1:
            raise ExpressionError("chained comparisons are not supported; use explicit parentheses")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            _check_exponent(node.right)
        if isinstance(node, ast.Call):
            _check_call(node)
    return tree


def _check_exponent(node: ast.expr) -> None:
    if isinstance(node, ast.Constant) and abs(float(node.value)) > MAX_EXPONENT:
        raise ExpressionError(f"exponent larger than {MAX_EXPONENT} is not allowed")


def _check_call(node: ast.Call) -> None:
    if not isinstance(node.func, ast.Name):
        raise ExpressionError("only direct calls to allowlisted functions are permitted")
    name = node.func.id
    if name not in FUNCTIONS:
        allowed = ", ".join(sorted(FUNCTIONS))
        raise ExpressionError(f"unknown function {name!r}; allowed functions are: {allowed}")
    if node.keywords:
        raise ExpressionError(f"{name}() does not accept keyword arguments")
    _, lo, hi = FUNCTIONS[name]
    argc = len(node.args)
    if not lo <= argc <= hi:
        expected = str(lo) if lo == hi else f"{lo}-{hi}"
        raise ExpressionError(f"{name}() takes {expected} argument(s), got {argc}")


def expression_variables(expression: str | ast.Expression) -> set[str]:
    """Return the band names referenced by an expression.

    Function names and the mathematical constants in :data:`CONSTANTS` are not
    included -- the result is exactly the set of arrays the caller must supply.
    """
    tree = parse_expression(expression) if isinstance(expression, str) else expression
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in FUNCTIONS and node.id not in CONSTANTS:
            names.add(node.id)
    return names


def evaluate(tree: ast.Expression, variables: Mapping[str, Any]) -> Any:
    """Evaluate a pre-validated expression tree against ``variables``.

    Args:
        tree: A tree returned by :func:`parse_expression`.
        variables: Mapping of band name to numpy array (or scalar).

    Returns:
        The resulting numpy array.

    Raises:
        ExpressionError: If the expression references an unbound name.
    """
    with np.errstate(all="ignore"):
        return _eval_node(tree.body, variables)


def safe_eval(expression: str, variables: Mapping[str, Any]) -> Any:
    """Parse, validate and evaluate ``expression`` in one step."""
    return evaluate(parse_expression(expression), variables)


def _eval_node(node: ast.expr, variables: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        known = ", ".join(sorted(variables)) or "<none>"
        raise ExpressionError(f"unknown band {node.id!r}; bound bands are: {known}")
    if isinstance(node, ast.BinOp):
        op = _BINARY_OPS[type(node.op)]
        return op(_eval_node(node.left, variables), _eval_node(node.right, variables))
    if isinstance(node, ast.UnaryOp):
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand, variables))
    if isinstance(node, ast.Compare):
        op = _COMPARE_OPS[type(node.ops[0])]
        return op(_eval_node(node.left, variables), _eval_node(node.comparators[0], variables))
    if isinstance(node, ast.Call):
        func, _, _ = FUNCTIONS[node.func.id]  # type: ignore[union-attr]
        return func(*(_eval_node(arg, variables) for arg in node.args))
    # Unreachable for trees produced by parse_expression().
    raise ExpressionError(f"{type(node).__name__} is not allowed in band-math expressions")
