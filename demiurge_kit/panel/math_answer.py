"""Exact arithmetic for the chat panel: a message that is only a calculation is answered here, and the calculations inside a longer one go to the model already done.
In doubt it returns nothing, and the model answers as before."""
import re
import unicodedata
from decimal import Decimal, localcontext
from fractions import Fraction
from math import isqrt

LONGEST, DIGITS, PLACES, DEEPEST = 550, 40, 10, 20  # Characters of a message, digits of a result, decimals of one that does not end, parentheses inside parentheses.
NUMBER = r"[0-9]+(?:[.,][0-9]+)*"
# Words that are operators, longest first. A percent only counts as "N% of M".
WORDS = (
    (r"(?:dividido|dividida|dividir|divididos|divididas) por|divided by|dividido entre", "/"),
    (r"(?:multiplicado|multiplicada|multiplicados|multiplicadas) por|multiplied by|vezes|times|veces", "*"),
    (r"elevado a|elevada a|to the power of", "^"),
    (r"ao quadrado|squared|al cuadrado", "^2"),
    (r"ao cubo|cubed|al cubo", "^3"),
    (r"(?:a )?raiz quadrada de|(?:the )?square root of|(?:la )?raiz cuadrada de", "r"),
    (r"(?:%|por cento|percent|por ciento) (?:de|do|da|of)", "p"),
    (r"mais|plus|mas", "+"),
    (r"menos|minus", "-"),
)
ASK = re.compile(r"(?:(?:oi|ola|hi|hello)[,!.]? )?(?:(?:me )?(?:diga|diz|fala|fale)(?: me)?,? )?(?:quanto (?:e|da|fica|sao|vale)|qual (?:e )?(?:o )?(?:resultado|valor) (?:de|da conta)|calcul[ae]r?|resolv[ae]|faz a conta(?: de)?|what is|what's|whats|how much is|calculate|compute|cuanto (?:es|son)|calcula)(?: a conta)?:? ")
END = re.compile(r"(?:,? ?(?:por favor|please|pfv|pf))?(?: ?[?!.])*(?: (?:responda|responde|diga) (?:so|somente|apenas) (?:com )?o (?:resultado|numero)(?:, sem explicar)?\.?| (?:reply|answer) with (?:only the result|the result only|just the number)(?:, in digits|, no explanation)?\.?)?$")
CLEAR = set("+*^rp")  # Operators that are never a date, a score, a range or a size. "-", "/" and "x" need the question or a "=", or to be written in words.


class Doubt(Exception):
    pass


def fold(text):
    """Small letters without accents, one character for each one, so that places in it are places in the text."""
    out = []
    for c in text:
        plain = unicodedata.normalize("NFD", c.lower())
        out.append(plain[0] if plain else c)
    return "".join(out)


def read_point(numbers):
    """Which sign is the decimal point in these numbers. "1.500" alone says nothing: doubt, unless another number tells."""
    told, unsure = set(), False
    for n in numbers:
        signs = re.findall(r"[.,]", n)
        if not signs:
            continue
        groups = re.split(r"[.,]", n)
        if len(set(signs)) == 2:
            if signs.count(signs[-1]) != 1 or any(len(g) != 3 for g in groups[1:-1]) or len(groups[0]) > 3:
                raise Doubt
            told.add(signs[-1])
        elif len(signs) > 1:
            if any(len(g) != 3 for g in groups[1:]) or not 1 <= len(groups[0]) <= 3:
                raise Doubt
            told.add("." if signs[0] == "," else ",")
        elif len(groups[1]) != 3 or len(groups[0]) > 3 or groups[0].startswith("0"):
            told.add(signs[0])
        else:
            unsure = True
    if len(told) > 1 or unsure and not told:
        raise Doubt
    return told.pop() if told else None


def read_number(text, point):
    thousands = "," if point == "." else "."
    whole, _, rest = text.replace(thousands, "").partition(point or ".")
    if len(whole) > DIGITS or len(rest) > DIGITS:
        raise Doubt
    return Fraction(int(whole + rest), 10 ** len(rest))


def cut(text):
    """The pieces of an expression: numbers and one-letter operators. Anything else is a doubt."""
    for words, sign in WORDS:
        text = re.sub(rf"(?<![a-z])(?:{words})(?![a-z])", f" {sign} ", text)
    text = text.replace("**", "^").translate(str.maketrans("×·÷−–", "**/--"))
    text = re.sub(rf"(?<=[0-9)])(\s*)x(\s*)(?=[0-9(])", r"\1X\2", text)
    pieces, at = [], 0
    for match in re.finditer(rf"\s*({NUMBER}|[-+*/^()Xrp])", text):
        if match.start() != at:
            raise Doubt
        pieces.append(match[1])
        at = match.end()
    if text[at:].strip() or not pieces:
        raise Doubt
    return pieces


class Expression:
    """Sums of products of powers, with parentheses. Everything is a fraction; a root that is not exact makes the result approximate."""

    def __init__(self, pieces):
        self.pieces, self.at, self.depth, self.exact, self.used = pieces, 0, 0, True, set()
        self.point = read_point([p for p in pieces if p[0].isdigit()])
        self.value = self.add()
        if self.at < len(pieces):
            raise Doubt

    def peek(self):
        return self.pieces[self.at] if self.at < len(self.pieces) else ""

    def take(self):
        piece = self.peek()
        self.at += 1
        if piece in tuple("+-*/^Xrp"):
            self.used.add(piece)
        return piece

    def add(self):
        value = self.multiply()
        while self.peek() in ("+", "-"):
            value = value + self.multiply() if self.take() == "+" else value - self.multiply()
        return value

    def multiply(self):
        value = self.sign()
        while self.peek() in ("*", "X", "/"):
            if self.take() == "/":
                below = self.sign()
                if not below:
                    raise Doubt
                value /= below
            else:
                value *= self.sign()
        return value

    def sign(self):
        if self.peek() != "-":
            return self.power()
        self.at += 1  # A minus of a number is not an operator.
        if self.peek() == "-":
            raise Doubt
        return -self.power()

    def power(self):
        base = self.one()
        if self.peek() == "p":  # N% of M.
            self.take()
            return base * self.one() / 100
        if self.peek() != "^":
            return base
        self.take()
        turn = self.peek() == "-"
        self.at += turn
        high = self.one() * (-1 if turn else 1)
        if self.peek() == "^" or high.denominator != 1 or abs(high) > 999 or (not base and high <= 0):
            raise Doubt
        size = max(len(str(abs(base.numerator))), len(str(base.denominator)))
        if (size - 1) * abs(high) > 2 * DIGITS:
            raise Doubt
        return base ** int(high)

    def one(self):
        piece = self.take()
        if piece == "(":
            self.depth += 1
            if self.depth > DEEPEST:
                raise Doubt
            value = self.add()
            self.depth -= 1
            if self.take() != ")":
                raise Doubt
            return value
        if piece == "r":
            return self.root(self.one())
        if not piece[:1].isdigit():
            raise Doubt
        return read_number(piece, self.point)

    def root(self, value):
        if value < 0:
            raise Doubt
        up, down = isqrt(value.numerator), isqrt(value.denominator)
        if up * up == value.numerator and down * down == value.denominator:
            return Fraction(up, down)
        self.exact = False
        with localcontext() as c:
            c.prec = 2 * DIGITS
            return Fraction((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())

    def write(self, point):
        """The result, exact when it ends; if not, with `PLACES` decimals and a "≈" before it."""
        value, rest = self.value, self.value.denominator
        if len(str(abs(value.numerator) // value.denominator)) > DIGITS:
            raise Doubt
        for prime in (2, 5):
            while rest % prime == 0:
                rest //= prime
        places = 0
        if self.exact and rest == 1:
            while value.denominator != 1:
                value *= 10
                places += 1
            if places > DIGITS:
                raise Doubt
            digits, about = value.numerator, ""
        else:
            places, digits = PLACES, round(value * 10 ** PLACES)
            about = "≈ "
            if value and abs(value) < Fraction(1, 10 ** 4):
                raise Doubt  # Too few digits would be left.
        text = str(abs(digits)).rjust(places + 1, "0")
        text = text[:-places] + point + text[-places:] if places else text
        if about:
            text = text.rstrip("0").rstrip(point)
        return about + ("-" if digits < 0 else "") + text


def is_clear(expression, text):
    return bool(expression.used & CLEAR or re.search("[a-wyz]", text))


def pick_point(expression, text):
    """The decimal sign of the answer: the one the person used, or the one of the language."""
    if expression.point:
        return expression.point
    return "." if re.search(r"\b(?:what|how much|calculate|compute|plus|minus|times|divided|squared|root of|percent of|the|is|of)\b", text) else ","


def math_answer(text):
    """The result when the whole message is one calculation. None: the model answers."""
    if len(text) > LONGEST or not re.search(r"[0-9]", text):
        return None
    query = " ".join(fold(text).split())
    asked = ASK.match(query)
    body = query[asked.end():] if asked else query
    if re.search(r"[0-9)]\s*!", body):
        return None
    end = END.search(body)
    body = body[:end.start()] if end else body
    equals = re.search(r"\s*=\s*$", body)
    body = body[:equals.start()] if equals else body
    try:
        expression = Expression(cut(body))
        if not expression.used or not (asked or equals or is_clear(expression, body)):
            return None
        return expression.write(pick_point(expression, query))
    except Doubt:
        return None


SIGN = r"(?:\*\*|[-+*/^×·÷−–x]|" + "|".join(words for words, sign in WORDS if sign in "/*+-^") + ")"
START = r"(?:\( ?){0,5}(?:(?:a )?raiz quadrada de (?:\( ?)?|(?:the )?square root of (?:\( ?)?)?-?" + NUMBER
TAIL = r"(?: ?\)){0,5}(?: (?:ao quadrado|ao cubo|squared|cubed)(?![a-z])(?: ?\)){0,5})?"
INSIDE = re.compile(rf"(?<![\w.,/:+*^=()\[\]$-]){START}{TAIL}(?:\s*(?:{SIGN}|(?:%|por cento|percent) (?:de|do|da|of))\s*{START}{TAIL}){{1,40}}(?![!\w%/:*^+=(\[]|[.,-]\w|\s*[-+*/^×÷=]|\s*%| (?:mais|menos|vezes|dividid|multiplicad|elevad|plus|minus|times|divided|multiplied|to the power|ao |squared|cubed|por cento|percent))")


def math_notes(text, most=8):
    """[(calculation as written, result)] of the clear calculations inside a longer message."""
    if len(text) > 20000 or "```" in text or "`" in text:
        return []
    plain, notes = fold(text), []
    for match in INSIDE.finditer(plain):
        try:
            if plain[match.end():].lstrip().startswith("!"):
                continue
            expression = Expression(cut(match[0]))
            asked = re.search(r"(?:quanto (?:e|da|fica|sao)|what is|how much is|calcul[ae]|calculate|compute|resolv[ae]):? $", plain[:match.start()])
            if not expression.used or not (asked or is_clear(expression, match[0])):
                continue
            note = (text[match.start():match.end()].strip(), expression.write(pick_point(expression, plain)))
        except Doubt:
            continue
        if note not in notes:
            notes.append(note)
        if len(notes) == most:
            break
    return notes


def write_notes(notes):
    """What the model reads after the message of the person."""
    return "\n\n[Calculator: " + "; ".join(f"{asked} {result if result[0] == '≈' else '= ' + result}" for asked, result in notes) + "]" if notes else ""
