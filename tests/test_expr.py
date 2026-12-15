import re

import pytest

from llm_arch_cli.expr import FormulaError, evaluate, format_number, substitute

NNBSP = "\u202f"


@pytest.mark.parametrize(
    ("formula", "variables", "expected"),
    [
        ("2 + 3 · 4", {}, 14),
        ("(2 + 3) × 4 − 1", {}, 19),
        ("2 * 3 - 4 / 2", {}, 4),
        ("10 − 4 − 3", {}, 3),
        ("24 / 4 / 2", {}, 3),
        ("-2 · 3", {}, -6),
        ("2 · −3", {}, -6),
        ("--4", {}, 4),
        ("min(T, W) / 2", {"T": 10, "W": 4}, 2),
        ("max(1, 7, 3)", {}, 7),
        ("min(5)", {}, 5),
        ("ceil(7 / 2) + floor(7 / 2)", {}, 7),
        ("ceil(-1.5)", {}, -1),
        ("V · d + d_h", {"V": 151936, "d": 4096, "d_h": 128}, 151936 * 4096 + 128),
        ("0.5 · x", {"x": 3}, 1.5),
        (".25 · 8", {}, 2),
    ],
)
def test_evaluates_arithmetic_with_precedence_unicode_operators_and_functions(
    formula, variables, expected
):
    result = evaluate(formula, variables)
    assert result == expected
    assert type(result) is type(expected)


def test_whole_results_are_exact_ints_beyond_float_precision():
    flops = evaluate("6 · N · D", {"N": 671_000_000_123, "D": 14_800_000_000_017})
    assert flops == 6 * 671_000_000_123 * 14_800_000_000_017


def test_division_is_exact_until_the_result():
    assert evaluate("x / 3 · 3", {"x": 1}) == 1
    assert evaluate("n_q / n_kv", {"n_q": 32, "n_kv": 8}) == 4


def test_float_symbols_are_accepted():
    assert evaluate("tflops · mfu", {"tflops": 123, "mfu": 0.4}) == pytest.approx(49.2)


@pytest.mark.parametrize(
    ("formula", "variables", "message"),
    [
        ("a + 1", {}, "Unknown symbol a"),
        ("log(4)", {}, "Unknown function log"),
        ("ceil(1, 2)", {}, "ceil takes 1 argument"),
        ("x + 1", {"x": True}, "Symbol x is not a number"),
        ("x + 1", {"x": "3"}, "Symbol x is not a number"),
        ("x + 1", {"x": float("nan")}, "Symbol x is not a finite number"),
        ("x + 1", {"x": float("inf")}, "Symbol x is not a finite number"),
        ("1 / (2 − 2)", {}, "Division by zero"),
        ("1.2.3 + 1", {}, 'Bad number "1.2.3"'),
        ("(1 + 2", {}, "Unexpected end"),
        ("1 + 2)", {}, 'Unexpected ")"'),
        ("1 2", {}, 'Unexpected "2"'),
        ("", {}, "Unexpected end"),
        ("min(1,)", {}, 'Unexpected ")"'),
    ],
)
def test_rejects_bad_formulas_naming_the_problem(formula, variables, message):
    with pytest.raises(FormulaError, match=re.escape(message)) as error:
        evaluate(formula, variables)
    assert formula in str(error.value)


def test_substitute_fills_in_grouped_numbers_and_keeps_functions():
    assert (
        substitute("V · d + min(T, W)", {"V": 151936, "d": 4096, "T": 1, "W": 2})
        == f"151{NNBSP}936 · 4{NNBSP}096 + min(1, 2)"
    )


def test_substitute_keeps_unknown_symbols_and_parenthesises_negatives():
    assert substitute("a − b + c", {"a": 1, "b": -3}) == "1 − (-3) + c"


def test_substituted_formula_evaluates_to_the_same_value():
    variables = {"a": 5, "b": -3, "c": 0.25}
    formula = "a − b · c + max(a, b)"
    plain = substitute(formula, variables).replace(NNBSP, "")
    assert evaluate(plain, {}) == evaluate(formula, variables)


def test_substitute_treats_a_function_name_without_call_as_a_symbol():
    assert substitute("min + 1", {"min": 2}) == "2 + 1"


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0, "0"),
        (151936, f"151{NNBSP}936"),
        (-1234567, f"-1{NNBSP}234{NNBSP}567"),
        (4.0, "4"),
        (12345.67, f"12{NNBSP}345.7"),
        (12345.04, f"12{NNBSP}345"),
        (0.4, "0.4"),
        (1234.56789, "1234.57"),
        (0.0000123456789, "0.0000123457"),
        (-2.5, "-2.5"),
        (10**21, "1.0000 × 10^21"),
        (1.234567e25, "1.2346 × 10^25"),
        (float("inf"), "inf"),
    ],
)
def test_format_number(value, text):
    assert format_number(value) == text


@pytest.mark.parametrize(
    ("formula", "value"),
    [("10^12", 10**12), ("-2^2", -4), ("2^3^2", 512), ("(-2)^2", 4), ("2^-1", 0.5),
     ("x^2", 9), ("2 · 10^3 + 1", 2001), ("min(4, 3)^2 / 2", 4.5)],
)  # fmt: skip
def test_power_binds_tighter_than_minus_and_associates_right(formula, value):
    assert evaluate(formula, {"x": -3}) == value


@pytest.mark.parametrize(
    ("formula", "message"),
    [("2^0.5", "Exponent 1/2 is not a whole number"), ("0^-1", "Division by zero"),
     ("2^", "Unexpected end of formula")],
)  # fmt: skip
def test_power_errors(formula, message):
    with pytest.raises(FormulaError, match=re.escape(message)):
        evaluate(formula, {})


def test_sqrt_is_exact_for_squares_and_rejects_negatives():
    assert evaluate("sqrt(16)", {}) == 4 and evaluate("sqrt(9 / 4)", {}) == 1.5
    assert evaluate("sqrt(2)", {}) == pytest.approx(2**0.5)
    with pytest.raises(
        FormulaError, match=re.escape("sqrt of a negative number, -1, in: sqrt(-1)")
    ):
        evaluate("sqrt(-1)", {})
