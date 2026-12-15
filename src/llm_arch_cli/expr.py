"""Evaluator of formula strings.

Every number the tool prints is computed by evaluating the formula string it shows, so the
explanation cannot drift from the value. Grammar: numbers, identifiers, ``+ - − * · × /``,
``^`` with a whole exponent (tighter than unary minus, right to left), parentheses and the
functions ``min max ceil floor sqrt``.
"""

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

type Number = int | float

NARROW_NBSP = "\u202f"
EXPONENT_FROM = 10**21

MULTIPLY = {"*", "·", "×"}
MINUS = {"-", "−"}
PUNCTUATION = {"+", "/", "^", "(", ")", ","}

NUMBER = re.compile(r"\d+(\.\d+)?|\.\d+")
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
NUMBER_RUN = re.compile(r"[0-9.]+")


def _min(*args: Fraction) -> Fraction:
    return min(args)


def _max(*args: Fraction) -> Fraction:
    return max(args)


def _ceil(x: Fraction) -> Fraction:
    return Fraction(math.ceil(x))


def _floor(x: Fraction) -> Fraction:
    return Fraction(math.floor(x))


def _sqrt(x: Fraction) -> Fraction:
    """Exact for a square of a fraction, otherwise as close as a float gets."""
    if x < 0:
        raise FormulaError(f"sqrt of a negative number, {x},")
    num, den = math.isqrt(x.numerator), math.isqrt(x.denominator)
    if num * num == x.numerator and den * den == x.denominator:
        return Fraction(num, den)
    return Fraction(math.sqrt(x))


FUNCTIONS: dict[str, tuple[Callable[..., Fraction], int | None]] = {
    "min": (_min, None),
    "max": (_max, None),
    "ceil": (_ceil, 1),
    "floor": (_floor, 1),
    "sqrt": (_sqrt, 1),
}


class FormulaError(ValueError):
    """A formula that cannot be parsed or evaluated with the given symbols."""


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str  # "num", "id", or the operator / punctuation character itself
    text: str


def _tokenize(formula: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    while i < len(formula):
        c = formula[i]
        if c.isspace():
            i += 1
        elif c in "0123456789.":
            run = NUMBER_RUN.match(formula, i)
            assert run is not None
            if not NUMBER.fullmatch(run.group()):
                raise FormulaError(f'Bad number "{run.group()}" in formula: {formula}')
            tokens.append(_Token("num", run.group()))
            i = run.end()
        elif ident := IDENTIFIER.match(formula, i):
            tokens.append(_Token("id", ident.group()))
            i = ident.end()
        elif c in MULTIPLY:
            tokens.append(_Token("*", c))
            i += 1
        elif c in MINUS:
            tokens.append(_Token("-", c))
            i += 1
        elif c in PUNCTUATION:
            tokens.append(_Token(c, c))
            i += 1
        else:
            raise FormulaError(f'Unexpected "{c}" in formula: {formula}')
    return tokens


def _exact(name: str, value: object, formula: str) -> Fraction:
    # bool is an int subclass, but True in a formula is always a bug upstream.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FormulaError(f"Symbol {name} is not a number in: {formula}")
    if isinstance(value, float) and not math.isfinite(value):
        raise FormulaError(f"Symbol {name} is not a finite number in: {formula}")
    return Fraction(value)


class _Parser:
    """Recursive descent over the tokens, computing in exact rationals as it goes."""

    def __init__(self, formula: str, variables: Mapping[str, Number]) -> None:
        self.formula = formula
        self.variables = variables
        self.tokens = _tokenize(formula)
        self.pos = 0

    def _peek(self) -> _Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _take(self, kind: str | None = None) -> _Token:
        token = self._peek()
        if token is None:
            raise FormulaError(f"Unexpected end of formula: {self.formula}")
        if kind is not None and token.kind != kind:
            raise FormulaError(
                f'Expected "{kind}", found "{token.text}" in formula: {self.formula}'
            )
        self.pos += 1
        return token

    def _next_is(self, *kinds: str) -> bool:
        token = self._peek()
        return token is not None and token.kind in kinds

    def parse(self) -> Fraction:
        value = self._expression()
        if (extra := self._peek()) is not None:
            raise FormulaError(f'Unexpected "{extra.text}" in formula: {self.formula}')
        return value

    def _expression(self) -> Fraction:
        value = self._term()
        while self._next_is("+", "-"):
            op = self._take().kind
            right = self._term()
            value = value + right if op == "+" else value - right
        return value

    def _term(self) -> Fraction:
        value = self._factor()
        while self._next_is("*", "/"):
            op = self._take().kind
            right = self._factor()
            if op == "*":
                value *= right
            elif right == 0:
                raise FormulaError(f"Division by zero in formula: {self.formula}")
            else:
                value /= right
        return value

    def _factor(self) -> Fraction:
        if self._next_is("-"):
            self._take()
            return -self._factor()
        base = self._atom()
        if not self._next_is("^"):
            return base
        self._take()
        exponent = self._factor()
        if exponent.denominator != 1:
            raise FormulaError(f"Exponent {exponent} is not a whole number in: {self.formula}")
        if base == 0 and exponent < 0:
            raise FormulaError(f"Division by zero in formula: {self.formula}")
        return base**exponent.numerator

    def _atom(self) -> Fraction:
        token = self._take()
        match token.kind:
            case "num":
                return Fraction(token.text)
            case "(":
                value = self._expression()
                self._take(")")
                return value
            case "id" if self._next_is("("):
                return self._call(token.text)
            case "id":
                if token.text not in self.variables:
                    raise FormulaError(f"Unknown symbol {token.text} in: {self.formula}")
                return _exact(token.text, self.variables[token.text], self.formula)
        raise FormulaError(f'Unexpected "{token.text}" in formula: {self.formula}')

    def _call(self, name: str) -> Fraction:
        if name not in FUNCTIONS:
            raise FormulaError(f"Unknown function {name} in: {self.formula}")
        function, arity = FUNCTIONS[name]
        self._take("(")
        args = [self._expression()]
        while self._next_is(","):
            self._take()
            args.append(self._expression())
        self._take(")")
        if arity is not None and len(args) != arity:
            raise FormulaError(
                f"{name} takes {arity} argument(s), got {len(args)} in: {self.formula}"
            )
        try:
            return function(*args)
        except FormulaError as error:
            raise FormulaError(f"{error} in: {self.formula}") from error


def evaluate(formula: str, variables: Mapping[str, Number]) -> Number:
    """Evaluate a formula with the given symbol values.

    Arithmetic is exact (rational), so parameter counts stay exact at any size; the result is an
    int when it is a whole number and a float otherwise.

    Raises:
        FormulaError: On a syntax error, an unknown symbol or function, a symbol that is not a
            finite number, or a division by zero.
    """
    value = _Parser(formula, variables).parse()
    return value.numerator if value.denominator == 1 else float(value)


def _group(digits: str) -> str:
    return re.sub(r"\B(?=(\d{3})+(?!\d))", NARROW_NBSP, digits)


def format_number(value: Number) -> str:
    """Format a number for people: thousands grouped with a narrow no-break space.

    Whole numbers are exact; from 10^21 on they become ``1.2346 × 10^21``. Other numbers keep
    one decimal from 10 000 on, so a substituted value is not silently rounded, and six
    significant digits below that.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    if magnitude >= EXPONENT_FROM:
        return f"{value:.4e}".replace("e+", " × 10^")
    if isinstance(value, int) or value.is_integer():
        return sign + _group(str(int(magnitude)))
    if magnitude >= 10**4:
        whole, fraction = f"{magnitude:.1f}".split(".")
        return sign + _group(whole) + ("" if fraction == "0" else f".{fraction}")
    return sign + format(Decimal(f"{magnitude:.6g}").normalize(), "f")


def substitute(formula: str, variables: Mapping[str, Number]) -> str:
    """Return the formula with every known symbol replaced by its formatted value.

    Function names stay; unknown symbols stay as they are; negative values are parenthesised so
    the result still reads as the same expression.
    """

    def replace(match: re.Match[str]) -> str:
        name = match.group()
        if name in FUNCTIONS and formula[match.end() :].lstrip().startswith("("):
            return name
        if name not in variables:
            return name
        value = variables[name]
        text = format_number(value)
        return f"({text})" if value < 0 else text

    return IDENTIFIER.sub(replace, formula)
