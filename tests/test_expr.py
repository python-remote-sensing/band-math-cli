"""Tests for the safe expression evaluator, including its security properties."""

from __future__ import annotations

import numpy as np
import pytest

from band_math.expr import (
    MAX_EXPONENT,
    ExpressionError,
    expression_variables,
    parse_expression,
    safe_eval,
)

# Expressions that must never be accepted.  Each one is a real technique for
# breaking out of a naive eval()-based calculator.
MALICIOUS = [
    "__import__('os').system('rm -rf /')",
    "().__class__.__bases__[0].__subclasses__()",
    "red.__class__",
    "red.tobytes()",
    "open('/etc/passwd').read()",
    "eval('1+1')",
    "exec('x=1')",
    "globals()",
    "locals()",
    "getattr(red, 'sum')()",
    "[x for x in range(10)]",
    "lambda: 1",
    "red if red else nir",
    "{'a': 1}",
    "[1, 2, 3]",
    "(1, 2)",
    "red[0]",
    "'string'",
    "f'{red}'",
    "red := 1",
    "red.sum",
    "print(red)",
    "np.sum(red)",
    "sum(red)",
]


@pytest.mark.parametrize("expression", MALICIOUS)
def test_malicious_expressions_are_rejected(expression: str) -> None:
    with pytest.raises(ExpressionError):
        parse_expression(expression)


@pytest.mark.parametrize("expression", MALICIOUS)
def test_malicious_expressions_never_evaluate(expression: str) -> None:
    with pytest.raises(ExpressionError):
        safe_eval(expression, {"red": np.ones((2, 2)), "nir": np.ones((2, 2))})


def test_attribute_access_cannot_reach_dunders() -> None:
    """The classic sandbox escape chain must fail at parse time, not run time."""
    with pytest.raises(ExpressionError, match="Attribute is not allowed"):
        parse_expression("(1).__class__.__mro__")


def test_unknown_function_is_rejected_with_a_helpful_message() -> None:
    with pytest.raises(ExpressionError, match="unknown function 'sin'"):
        parse_expression("sin(red)")


def test_indirect_call_is_rejected() -> None:
    with pytest.raises(ExpressionError):
        parse_expression("clip(red, 0, 1)(nir)")


def test_keyword_arguments_are_rejected() -> None:
    with pytest.raises(ExpressionError, match="keyword arguments"):
        parse_expression("clip(red, a_min=0, a_max=1)")


def test_wrong_arity_is_rejected() -> None:
    with pytest.raises(ExpressionError, match=r"sqrt\(\) takes 1 argument"):
        parse_expression("sqrt(red, nir)")


def test_huge_exponent_is_rejected() -> None:
    with pytest.raises(ExpressionError, match="exponent"):
        parse_expression(f"red ** {MAX_EXPONENT + 1}")
    parse_expression(f"red ** {MAX_EXPONENT}")


def test_string_literals_are_rejected() -> None:
    with pytest.raises(ExpressionError, match="only numeric literals"):
        parse_expression("clip(red, 0, 'x')")


def test_empty_expression_is_rejected() -> None:
    with pytest.raises(ExpressionError, match="empty"):
        parse_expression("   ")


def test_syntax_error_is_reported_cleanly() -> None:
    with pytest.raises(ExpressionError, match="could not parse"):
        parse_expression("(nir - red")


def test_multiline_expression_is_rejected() -> None:
    with pytest.raises(ExpressionError, match="single line"):
        parse_expression("red\nnir")


def test_unbound_name_is_rejected_at_evaluation() -> None:
    with pytest.raises(ExpressionError, match="unknown band 'swir16'"):
        safe_eval("nir - swir16", {"nir": np.ones((2, 2))})


def test_expression_variables_excludes_functions_and_constants() -> None:
    names = expression_variables("sqrt(nir) * pi - clip(red, 0, 1)")
    assert names == {"nir", "red"}


def test_ndvi_arithmetic() -> None:
    red = np.array([[0.1, 0.2]])
    nir = np.array([[0.5, 0.2]])
    result = safe_eval("(nir - red) / (nir + red)", {"red": red, "nir": nir})
    np.testing.assert_allclose(result, [[0.4 / 0.6, 0.0]])


def test_evi_arithmetic_matches_hand_computation() -> None:
    variables = {
        "blue": np.array([0.05]),
        "red": np.array([0.10]),
        "nir": np.array([0.50]),
    }
    result = safe_eval("2.5 * ((nir - red) / (nir + 6.0 * red - 7.5 * blue + 1.0))", variables)
    # denominator = 0.5 + 0.6 - 0.375 + 1.0 = 1.725
    np.testing.assert_allclose(result, [2.5 * (0.4 / 1.725)])


def test_division_by_zero_is_non_finite_and_never_raises() -> None:
    """Zero denominators must not raise or emit warnings, even under errstate raise."""
    red = np.array([1.0, 0.0])
    nir = np.array([-1.0, 0.0])
    with np.errstate(all="raise"):
        result = safe_eval("(nir - red) / (nir + red)", {"red": red, "nir": nir})
    assert not np.isfinite(result).any()
    assert np.isnan(result[1])


def test_sqrt_of_negative_yields_nan() -> None:
    result = safe_eval("sqrt(red)", {"red": np.array([-4.0, 4.0])})
    assert np.isnan(result[0])
    assert result[1] == pytest.approx(2.0)


def test_log_of_zero_yields_nan_or_neg_inf_without_raising() -> None:
    result = safe_eval("log(red)", {"red": np.array([0.0, 1.0])})
    assert not np.isfinite(result[0])
    assert result[1] == pytest.approx(0.0)


def test_where_and_comparison_operators() -> None:
    ndvi = np.array([-0.2, 0.4, 0.9])
    result = safe_eval("where(x > 0.5, 1.0, 0.0)", {"x": ndvi})
    np.testing.assert_allclose(result, [0.0, 0.0, 1.0])


def test_chained_comparison_is_rejected() -> None:
    with pytest.raises(ExpressionError, match="chained comparisons"):
        parse_expression("0 < red < 1")


def test_boolean_masks_via_bitwise_operators() -> None:
    a = np.array([0.1, 0.9])
    b = np.array([0.9, 0.1])
    result = safe_eval("(a > 0.5) | (b > 0.5)", {"a": a, "b": b})
    assert result.tolist() == [True, True]


def test_msavi2_expression_evaluates() -> None:
    variables = {"nir": np.array([0.5]), "red": np.array([0.1])}
    result = safe_eval(
        "(2.0 * nir + 1.0 - sqrt(power(2.0 * nir + 1.0, 2.0) - 8.0 * (nir - red))) / 2.0",
        variables,
    )
    expected = (2.0 * 0.5 + 1.0 - np.sqrt((2.0 * 0.5 + 1.0) ** 2 - 8.0 * 0.4)) / 2.0
    np.testing.assert_allclose(result, [expected])
