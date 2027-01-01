"""The calculator alone: what it must answer, what it must leave to the model, and random calculations against another way of doing them. Run: python tests/test_math_answer.py"""
import random, sys, time
from fractions import Fraction
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "panel"))
from math_answer import math_answer, math_notes, write_notes

ANSWERS = {
    "2+2": "4", "2 + 2 =": "4", "2+2=?": "4", "Quanto é 13 x 17?": "221", "quanto é 13x17": "221", "13 * 17": "221", "Quanto dá 100 / 8?": "12,5", "100/8=": "12,5", "10 - 3 =": "7", "quanto é 10-3?": "7",
    "What is (13 plus 17) times (1 plus 11)?": "360", "What is 1 plus 11 minus 9 plus 5? Reply with only the result, in digits.": "8", "What is 100 / 8?": "12.5", "1,5 + 2,25": "3,75", "1.5 + 2.25": "3.75", "1.234,56 + 1": "1235,56", "1,234.56 + 1": "1235.56",
    "1.000,50 + 1.500": "2500,5", "15% de 250 =": "37,5", "Quanto é 15% de 250?": "37,5", "what is 15% of 250?": "37.5", "15 por cento de 80": "12", "2^10": "1024", "2**10": "1024", "2^-2": "0,25", "Quanto é a raiz quadrada de 144?": "12", "what is the square root of 2?": "≈ 1.4142135624",
    "quanto é 10 dividido por 3?": "≈ 3,3333333333", "Quanto é 7 ao quadrado?": "49", "quanto é 5 ao quadrado mais 1": "26", "-3 + 5": "2", "5 * -2": "-10", "-2^2 + 0": "-4", "8/2*(2+2)": "16", "0.1 + 0.2": "0.3", "((1+2)*3)": "9", "Calcule 12 vezes 12, por favor": "144",
    "99999999999 * 99999999999": "9999999999800000000001", "10 mais 5 vezes 2": "20", "quanto é 1 - 1?": "0", "2 × 3 ÷ 4": "1,5", "quanto é 1.234.567 + 1?": "1234568", "Qual é o resultado de 45 + 55?": "100", "cuánto es 3 más 4?": "7", "Me diga quanto é 9 vezes 9": "81",
}
MODEL = ["", "oi", "31/12", "31/12/2026", "3-2", "24/7", "50/50", "1920x1080", "3 x 2", "10 - 3", "2019-2020", "5", "quanto é 5?", "1.500 + 1", "1,500 + 1", "200 + 10%", "quanto é 200 + 10%?", "10 % 3", "2(3+4)", "(2)(3)", "2^3^2", "quanto é 5/0?", "0/0=", "0^0", "9^999", "2 + 2 maçãs",
    "+55 11 99999-9999", "(11) 99999-9999", "192.168.0.1 + 1", "1.2.3 + 1", "C++ 17", "a + b", "x + 2 = 5", "2 + x", "2 + 2 = 5", "2 + 2 = 4?", "Quanto é 2 + 2 em binário?", "Quanto é 2+2? Explique.", "Por que 2 + 2 é 4?", "2 +", "+ 2", "(2 + 2", "2 + 2)", "2 ++ 2", "2 -- 2", "3 + 4 e 5 + 6", "2+2; 3+3",
    "Ana tinha 3 caixas com 12 lápis. Quantos lápis?", "doze vezes sete", "raiz de 9", "raiz quadrada de -4", "import os", "__import__('os').system('ls')", "1e5 + 1", "1_000 + 1", "٣ + ٤", "² + 2", "2² + 1", "1 + 1" + " + 1" * 300, "(" * 200 + "1+1" + ")" * 200, "1/3000000 + 0", "10:30 + 45", "quanto é 1,2,3 + 1?", "12,34.5 + 1", "R$ 10 + R$ 5", "10 mais ou menos 2", "mais 5", "5 vezes", "vezes 2", "menos 3"]
NOTES = {
    "Comprei 13 * 17 parafusos e perdi 21. Quantos sobraram?": [("13 * 17", "221")], "A sala tem 12 vezes 8 lugares. Escreva um convite.": [("12 vezes 8", "96")], "Quanto é 25 x 4 em binário?": [("25 x 4", "100")], "Explique por que (2 + 3) * 4 dá esse valor.": [("(2 + 3) * 4", "20")],
    "Meu salário é 3200 e gasto 15% de 3200 com luz, e 10 + 5 com gás.": [("15% de 3200", "480"), ("10 + 5", "15")], "If I pay 12.5 * 4 dollars, what is the change from 100?": [("12.5 * 4", "50")], "Tenho 10 dividido por 3 metros.": [("10 dividido por 3", "≈ 3,3333333333")],
}
NOTHING = ["Nos vemos dia 31/12 às 10:30.", "O jogo foi 3-2 e o outro 1 - 0.", "De 2019 - 2020 morei lá.", "Uma tela 1920x1080.", "A mesa mede 2 x 3 m.", "Ligue para +55 11 99999-9999.", "Use `2 + 2` no código.", "```\nprint(1 + 1)\n```", "Versão 1.2.3 + patch", "O IP é 192.168.0.1", "a[1 + 2]", "f(1 + 2)", "2 + 2 = 5 está certo?", "x = 3 + y", "3 + 4x é a equação", "Dei 5 mais do que ele", "1.500 + 300 reais", "200 + 10% de desconto à vista", "Subiu 10% de manhã", "2^3^2 é ambíguo", "Some 5 + 3 + x"]


def draw(r, depth=0):
    """A random calculation: as a person writes it, and its value done step by step with fractions, by this code and not by the calculator."""
    if depth > 2 or r.random() < .3:
        n = r.randint(0, 9999)
        if r.random() < .3:
            return f"{n // 100}.{n % 100:02}", Fraction(n, 100), 3
        return str(n), Fraction(n), 3
    sign = r.choice("+-*/")
    (a, x, i), (b, y, j) = draw(r, depth + 1), draw(r, depth + 1)
    level = 1 if sign in "+-" else 2
    a = f"({a})" if i < level else a
    b = f"({b})" if j < level or j == level and sign in "-/" else b
    if sign == "/" and not y:
        sign = "*"
    return a + r.choice(["", " "]).join(["", sign, ""]) + b, x + y if sign == "+" else x - y if sign == "-" else x * y if sign == "*" else x / y, level


def main():
    bad = 0
    def check(what, got, want):
        nonlocal bad
        if got != want: bad += 1; print("WRONG", repr(what)[:90], "gave", repr(got), "wanted", repr(want))
    for text, want in ANSWERS.items(): check(text, math_answer(text), want)
    for text in MODEL: check(text, math_answer(text), None)
    for text, want in NOTES.items(): check(text, math_notes(text), want); check(text, math_answer(text), None)
    for text in NOTHING: check(text, math_notes(text), []); check(text, math_answer(text), None)
    check("notes", write_notes([("13 * 17", "221"), ("10 / 3", "≈ 3,33")]), "\n\n[Calculator: 13 * 17 = 221; 10 / 3 ≈ 3,33]"); check("no notes", write_notes([]), "")
    r, answered, asked = random.Random(31), 0, 0
    for _ in range(20000):
        text, value, _level = draw(r); asked += _level < 3 or '(' in text; got = math_answer(text + " =")
        if got is None: continue
        answered += 1; about = got.startswith("≈ "); number = Fraction(got.removeprefix("≈ ").replace(",", "."))
        if (abs(number - value) > Fraction(1, 2 * 10 ** 10)) if about else number != value: bad += 1; print("WRONG", text, got, float(value))
    check("random calculations answered, at least 95%", answered >= .95 * asked, True)
    slow, slowest = 0, ''
    for text in [*ANSWERS, *MODEL, *NOTES, *NOTHING, "1+" * 9000, "(" * 19000, "1 " * 9000, "9" * 19000, "1 mais " * 2500, "quanto e " * 60]:
        begin = time.perf_counter(); math_answer(text); math_notes(text); took = time.perf_counter() - begin; slow, slowest = max((slow, slowest), (took, text[:12]))
    check("the slowest text, under 0.25 s", slow < .25, True)
    print(f"{len(ANSWERS)} answers, {len(MODEL)} left to the model, {len(NOTES) + len(NOTHING)} longer messages, {answered} of {asked} random calculations; slowest {slow * 1000:.1f} ms ({slowest!r})\nFAILS: {bad}"); return bad

if __name__ == "__main__": sys.exit(bool(main()))
