"""Tests of the words When, At(FirstWord), Along, Push, Skip, EndThinking and EndAnswer, without a model. Only the standard library.

    test_signals.py [GGUF FILE]    also compiles a program for a tiny model, for test_engine_rules"""
import math
import random
import re
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / 'compiler'))
import pulse_front as pulse  # noqa: E402

PLAIN = 'Circuit P { Group k = { Expert(3, 7), Head(2, 1) }; At(LastWord) { Scale(k, 0.0f); } Prove(k, Random(5)); }'
plain_before = pulse.write_circuits(pulse.compile_program(PLAIN))
import signals  # noqa: E402
from directions import Directions  # noqa: E402

LAYERS, HIDDEN = 12, 8
done, failures = 0, []


class FakeWords:
    """a vocabulary of numbers, enough for the compiler"""
    stop = 5

    class tokenizer:
        ids = {'<think>': 3, '</think>': 4}

    def __init__(self, layers=LAYERS, hidden=HIDDEN):
        self.layers, self.hidden = layers, hidden

    def cut(self, text):
        return [6] if text == '\n\n' else [7 + ord(c) % 20 for c in text]

    def ask(self, question):
        return [2, *self.cut(question), 5, 3, 6, 4, 6]


def check(good, what):
    global done
    done += 1
    if not good:
        failures.append(what)


def make_directions(folder, layers, hidden, names=('a', 'b')):
    draw = random.Random(7)
    for name in names:
        values = [draw.gauss(0, 1) for _ in range(layers * hidden)]
        head = repr({'descr': '<f4', 'fortran_order': False, 'shape': (layers, hidden)}).encode().ljust(117) + b'\n'
        (Path(folder) / f'{name}.npy').write_bytes(b'\x93NUMPY\x01\x00' + struct.pack('<H', len(head)) + head + struct.pack(f'<{len(values)}f', *values))
    return Directions(folder, layers, hidden)


FOLDER = tempfile.TemporaryDirectory()
CASES = make_directions(FOLDER.name, LAYERS, HIDDEN)
TOP = 'Concept a = Region("a");\nConcept b = Region("b");\n'             # the body starts on line 5


def compiled(body, top=TOP, words=FakeWords(), cases=CASES):
    """a body without the Keep that it needs gets one, which is then taken out of the file: these tests look at the rest"""
    added = 'Keep(' not in body
    keep = 'Keep({ "added" });' if added else ''
    plan = pulse.compile_program(f'{top}Circuit A\n{{\n{body}\n{keep}\n}}\n', dict(layers=words.layers, regions=cases.names))
    text = pulse.write_circuits(plan, words, cases)
    return re.sub(r'^keep .*\n', '', text, flags=re.M) if added else text


def bits(name, layer):
    raw = struct.unpack_from(f'<{HIDDEN}f', (Path(FOLDER.name) / f'{name}.npy').read_bytes()[-4 * LAYERS * HIDDEN:], layer * HIDDEN * 4)
    size = math.sqrt(sum(v * v for v in raw))
    return struct.pack(f'>{HIDDEN}f', *(v / size for v in raw)).hex()


def gives(body, *lines):
    try:
        got = [x for x in compiled(body).splitlines()[2:-1] if not x.startswith('stop ')]
    except pulse.SourceError as e:
        got = [str(e)]
    check(got == list(lines), f'{body}\n  wanted {lines}\n  came   {got}')


def wrong(body, part, line, top=TOP):
    res, plan = pulse.check_program(f'{top}Circuit A\n{{\n{body}\n}}\n', dict(layers=LAYERS, regions=CASES.names))
    errors = [f"line {e['line']}: {e['message']} ({e['hint']})" for e in res['errors']]
    check(plan is None and len(errors) == 1 and part in errors[0] and errors[0].startswith(f'line {line}:'), f'{body}\n  wanted "{part}" on line {line}, came {errors}')


S = 'Signal s = Along(3, a);\n'                                         # what follows is on line 6
OFF = '{ Scale(Head(5, 1), 0.0f); }'
A3, B7 = f"signal 3 {bits('a', 3)}", f"signal 7 {bits('b', 7)}"


def test_programs():
    check(signals.compile_program is pulse.compile_program and pulse.write_circuits(pulse.compile_program(PLAIN)) == plain_before, 'a program without the new words changed')
    off = 'scale head 5 1 0'
    gives(S + 'When(s > 0.25f) ' + OFF, A3, 'rule 0 1 0 again', 'when 0 above 0.25', off)
    gives(S + 'When(0.25f > s) ' + OFF, A3, 'rule 0 1 0 again', 'when 0 below 0.25', off)
    gives(S + 'When(1.0f - 2.0f * s > 0.5f) ' + OFF, A3, 'rule 0 1 0 again', 'when 0 below 0.25', off)
    gives(S + 'When(-s / 2.0f < 0.25f) ' + OFF, A3, 'rule 0 1 0 again', 'when 0 above -0.5', off)
    gives(S + 'When(s > 0.25f, Wait(1 + 1), Last(8), Fade(4), Once) ' + OFF, A3, 'rule 2 8 4 once', 'when 0 above 0.25', off)
    gives(S + 'When(s > 0.25f, ToTheEnd) ' + OFF, A3, 'rule 0 0 0 again', 'when 0 above 0.25', off)
    gives(S + 'When(s > 0.25f && Along(7, b) < 0.5f && s < 0.75f) ' + OFF, A3, B7, 'rule 0 1 0 again', 'when 0 above 0.25', 'when 1 below 0.5', 'when 0 below 0.75', off)
    gives('At(FirstWord) ' + OFF, 'rule 0 0 0 again', off)
    gives('At(FirstWord, Last(3)) ' + OFF, 'rule 0 3 0 again', off)
    gives('At(FirstWord, Fade(3)) ' + OFF, 'rule 0 1 3 again', off)
    gives('At(FirstWord, Wait(5)) ' + OFF, 'rule 5 0 0 again', off)
    gives(S + 'At(FirstWord) { Scale(Shared(9), 1.0f - 0.5f * s); Push(8, b, s * 2); }', A3, 'rule 0 0 0 again', 'scale shared 9 1 -0.5 0', f"push 8 {bits('b', 8)} 0 2 0")
    gives(S + 'At(FirstWord) { Scale(Shared(9), 0.5f + s - s.x); }'.replace(' - s.x', ' * 0.0f'), 'rule 0 0 0 again', 'scale shared 9 0.5')
    gives('At(FirstWord) { Push(8, 2.0f * b, -1); Skip(9); Skip(2); }', 'rule 0 0 0 again', f"push 8 {bits('b', 8)} -1", 'skip 9', 'skip 2')
    gives(S + 'When(s > 0.25f, Once) { EndThinking(); }\nAt(FirstWord, Wait(40)) EndAnswer();', A3, 'rule 0 1 0 once', 'when 0 above 0.25', 'end_of thinking 3 4 6', 'rule 40 0 0 again', 'end_of answer 5')
    gives('for (int i = 0; i < 2; i++) { When(Along(3, a) > 0.25f * i) { Scale(Head(5, i), 0.0f); } }', A3, 'rule 0 1 0 again', 'when 0 above 0', 'scale head 5 0 0', 'rule 0 1 0 again', 'when 0 above 0.25', 'scale head 5 1 0')
    gives('At(FirstWord) ' + OFF + '\nAt(Always) { Scale(Shared(1), 0.5f); }', 'always shared 1 0.5', 'rule 0 0 0 again', off)
    whole = compiled('Group k = { Head(2, 1) };\nAt(LastWord) { Scale(k, 0.0f); }\nProve(k, Random(5));\nRemove(4, a);\nKeep({ "x" });\nAt(FirstWord) ' + OFF)
    check([x.split()[0] for x in whole.splitlines()] == ['pulse', 'circuit', 'stop', 'remove', 'prove', 'last_word', 'keep', 'rule', 'scale', 'end'], whole)
    two = pulse.write_circuits(pulse.compile_program('Circuit A { At(FirstWord) { Skip(1); } Keep({ "x" }); }\n' + PLAIN), FakeWords())
    check(two == f"pulse 1\ncircuit A\nstop 5\nkeep 24 {' '.join(map(str, FakeWords().ask('x')))}\nrule 0 0 0 again\nskip 1\nend\n" + plain_before.removeprefix('pulse 1\n'), 'two circuits: ' + two)
    gives('Limit x = Along(3, a) > 0.25f;\nWhen(x) ' + OFF, A3, 'rule 0 1 0 again', 'when 0 above 0.25', off)


def test_errors():
    wrong(S + 'When(s) ' + OFF, 'When expected a comparison with a Signal but found Signal', 6)
    wrong(S + 'When(true) ' + OFF, 'found bool', 6)
    wrong(S + 'When(s > 0.2f || s < 0.1f) ' + OFF, 'one When for each side', 6)
    wrong(S + 'When(!(s > 0.2f)) ' + OFF, '< in the place of >', 6)
    wrong(S + 'When(s >= 0.2f) ' + OFF, 'compared with < or >', 6)
    wrong(S + 'When(s > Along(7, b)) ' + OFF, 'one signal at a time', 6)
    wrong(S + 'When(s > 0.2f && true) ' + OFF, 'decided in each word', 6)
    wrong(S + 'if (s > 0.2f) ' + OFF, 'write When(...)', 6)
    wrong(S + 'When(s > 1.0f) ' + OFF, 'this never happens', 6)
    wrong(S + 'When(s > 0.5f && s < 0.4f) ' + OFF, 'this never happens', 6)
    wrong(S + 'When(s > -1.5f) ' + OFF, 'this always happens', 6)
    wrong(S + 'When(s * 0 > 0.5f) ' + OFF, 'nothing is left of the signal', 6)
    wrong(S + 'When(s > 0.2f, Soon) ' + OFF, 'expected a time', 6)
    wrong(S + 'When(s > 0.2f, Last(2), Last(3)) ' + OFF, 'Last is twice', 6)
    wrong(S + 'When(s > 0.2f, Last(0)) ' + OFF, 'Last takes from 1', 6)
    wrong(S + 'When(s > 0.2f, Wait(-1)) ' + OFF, 'Wait takes from 0', 6)
    wrong(S + 'When(s > 0.2f, Last(1.5f)) ' + OFF, 'expected int but found float', 6)
    wrong(S + 'When(s > 0.2f, ToTheEnd, Fade(2)) ' + OFF, 'do not go together', 6)
    wrong('At(FirstWord, Once) ' + OFF, 'already happens only once', 5)
    wrong(S + 'When(s > 0.2f) { }', 'changes nothing', 6)
    wrong(S + 'When(s > 0.2f) { When(s > 0.3f) ' + OFF + ' }', 'inside another moment (join the conditions with &&)', 6)
    wrong('At(Always) { At(FirstWord) ' + OFF + ' }', 'inside another moment', 5)
    wrong('At(FirstWord) { At(Always) ' + OFF + ' }', 'At cannot be inside At(FirstWord)', 5)
    wrong('At(FirstWord) { Remove(3, a); }', 'Remove goes outside At(FirstWord)', 5)
    wrong('At(FirstWord) { Keep({ "x" }); }', 'Keep goes outside', 5)
    wrong('Push(3, a, 1.0f);', 'only works inside When', 5)
    wrong('At(Always) { Skip(3); }', 'only works inside When', 5)
    wrong(S + 'At(Always) { Scale(Shared(1), s); }', 'needs When or At(FirstWord)', 6)
    wrong('At(FirstWord) { Scale(Shared(1), 1.0f); }', 'strength 1 leaves', 5)
    wrong('At(FirstWord) { Scale(Shared(1), 0.5f); Scale(Shared(1), 0.2f); }', 'already changed on line 5', 5)
    wrong('At(FirstWord) { Scale(Shared(12), 0.5f); }', 'layer 12 does not exist', 5)
    wrong('At(FirstWord) { Skip(12); }', 'layer 12 does not exist', 5)
    wrong('At(FirstWord) { Skip(1); Skip(1); }', 'already skipped', 5)
    wrong('At(FirstWord) { Push(1, a, 0.0f); }', 'pushes nothing', 5)
    wrong('At(FirstWord) { Push(1, a - a, 1.0f); }', 'cancelled out', 5)
    wrong('At(FirstWord) { EndAnswer(); EndThinking(); }', 'already has a stop', 5)
    wrong('Signal s = Along(12, a);\nAt(FirstWord) ' + OFF, 'layer 12 does not exist', 5)
    wrong('Signal s = Along(3, "a");\nAt(FirstWord) ' + OFF, 'expected Concept but found Text', 5)
    wrong('Signal s = 1.0f;\nAt(FirstWord) ' + OFF, 'expected Signal but found float', 5)
    wrong('At(FirstWord) ' + OFF + '\nProve(Head(5, 1), Random(5));', 'a proof is only of what changes At(LastWord)', 6)
    wrong('At(FirstWord) ' + OFF + '\nAt(Always) { Scale(Shared(1), 0.5f); }\nProve(Head(5, 1), Random(5));', 'a proof is only of what changes At(LastWord)', 7)
    wrong('At(LastWord) ' + OFF + '\nProve(Head(5, 1), Random(5));\nAt(FirstWord) ' + OFF, 'its proof would not count this rule', 7)
    wrong('At(FirstWord) ' + OFF, "'A' acts beyond the last word and has no Keep", 3)
    wrong('At(FirstWord) ' + OFF + '\nAt(Always) { Scale(Head(5, 1), 0.5f); }\nKeep({ "x" });', 'the two strengths would multiply (use one of the two)', 5)
    wrong('At(FirstWord) { Push(1, a, 500.0f); }', 'reaches strength 500, out of range (it goes up to 3', 5)
    wrong(S + 'At(FirstWord) { Push(1, a, 2.0f - 1.5f * s); }', 'reaches strength 3.5', 6)
    for source, part in (('void Main() { At(FirstWord) { Skip(1); } }', 'only works inside a Circuit'), ('void Main() { Skip(1); }', "'Skip' only works inside a Circuit")):
        res, _ = pulse.check_program(source)
        check(len(res['errors']) == 1 and part in res['errors'][0]['message'], f'{source}: {res}')


def test_layers():
    """several removals in one layer: each one gives what was asked, in any order, and a single one is written as it always was"""
    draw = random.Random(3)
    w = [[draw.gauss(0, 1) for _ in range(5)] for _ in range(HIDDEN)]
    real = lambda text: struct.unpack(f'>{len(text) // 8}f', bytes.fromhex(text))  # noqa: E731
    along = lambda d, m: [sum(x * row[i] for x, row in zip(d, m)) for i in range(5)]  # noqa: E731

    def bend(body):
        """what the engine does with the lines, one after the other"""
        m = w
        for line in compiled(body).splitlines():
            kind, *rest = line.split()
            if kind in ('remove', 'route'):
                up, start = real(rest[4]), real(rest[-1])
                check(abs(sum(x * x for x in up) - 1) < 1e-6, f'size of {line[:40]}')
                f, seen = float(rest[2]) * (1 if kind == 'route' else -1), along(start, m)
                m = [[v + f * u * s for v, s in zip(row, seen)] for row, u in zip(m, up)]
        return m

    def left(m, name):
        """the share that stayed, 1: all of it"""
        d = real(bits(name, 4))
        now, before = along(d, m), along(d, w)
        return sum(x * y for x, y in zip(now, before)) / sum(y * y for y in before)

    gives('Remove(4, a, 0.5f);\nRemove(5, b);', f"remove 4 all 0.5 1 {bits('a', 4)}", f"remove 5 all 1 1 {bits('b', 5)}")
    for first, second in ((1.0, 1.0), (2.0, 2.0), (0.5, 3.0), (1.0, -0.7)):
        lines = [f"{'Remove' if f > 0 else 'Reinforce'}(4, {n}, {abs(f)}f);" for n, f in (('a', first), ('b', second))]
        both, turned = bend('\n'.join(lines)), bend('\n'.join(lines[::-1]))
        check(all(abs(left(both, n) - 1 + f) < 1e-5 for n, f in (('a', first), ('b', second))), f'asked {first} {second}, left {left(both, "a")} {left(both, "b")}')
        check(all(abs(x - y) < 1e-5 for p, q in zip(both, turned) for x, y in zip(p, q)), 'the order counts')
    moved = bend('Route(4, a, b);\nRemove(4, a);\nRemove(4, Region("b") + 3.0f * a, 0.5f);'.replace('Region("b")', 'b'))
    check(abs(left(moved, 'a')) < 1e-5, 'the way the route had stays closed')
    gives('Route(4, a, b);\nRemove(4, a);', f"route 4 all 1 1 {bits('b', 4)} {bits('a', 4)}", f"remove 4 all 1 1 {bits('a', 4)}")
    wrong('Remove(4, a);\nRemove(4, a, 0.5f);', 'layer 4 already changes this concept on line 5', 6)
    wrong('Remove(4, a);\nReinforce(4, -2.0f * a);', 'already changes this concept on line 5', 6)
    wrong('Remove(4, a);\nRoute(4, a, b);', 'nothing is left to carry (write the Route first', 6)
    wrong('Remove(4, a);', "'A' acts beyond the last word and has no Keep", 3)
    check('route 4' in compiled('Remove(4, a, 0.5f);\nRoute(4, a, b);'), 'half of it is still there to carry')
    check(compiled('Remove(4, a);\nRoute(4, b, a);\nRoute(4, a, b);').count('route 4') == 2, 'another route put something there again')
    try:
        compiled('Remove(4, a);\nRemove(4, a + 0.0001f * b);')
        check(False, 'two directions almost the same were accepted')
    except pulse.SourceError as e:
        check('almost the same one (leave out one of the lines 5, 6)' in str(e), str(e))


def test_warnings():
    """a rule that can only act in the next word compiles, and says so"""
    def warned(body):
        return pulse.compile_program(f'{TOP}Circuit A\n{{\n{body}\nKeep({{ "x" }});\n}}\n', dict(layers=LAYERS, regions=CASES.names)).get('warnings')
    check(warned(S + 'When(s > 0.2f, Once) { Scale(Head(2, 1), 0.0f); Push(3, b, 1.0f); Skip(4); }') == [(6, 'this rule is decided after layer 3, so layers 2, 3 only change in the next word')], 'late layers')
    check(warned(S + 'When(s > 0.2f, Once) { Scale(Head(4, 1), 0.0f); }') is None and warned(S + 'When(s > 0.2f) { Scale(Head(2, 1), 0.0f); }') is None, 'warned for nothing')


def write_tiny(path):
    """a program for the tiny model of the file, beside it"""
    from words import read_keys
    keys = read_keys(path)
    kind = keys['general.architecture']
    layers, hidden = keys[f'{kind}.block_count'] - keys.get(f'{kind}.nextn_predict_layers', 0), keys[f'{kind}.embedding_length']
    with tempfile.TemporaryDirectory() as folder:
        words, cases = FakeWords(layers, hidden), make_directions(folder, layers, hidden)
        last = layers - 1
        body = f'''Signal s = Along(0, a);
            Remove(1, b);
            At(Always) {{ Scale(Shared(0), 0.5f); }}
            At(LastWord) {{ Scale(Head(1, 0), 0.0f); }}
            Prove(Head(1, 0), Random(5));
            When(s > 0.0f, Last(2), Fade(1)) {{ Scale(Shared(1), 0.5f - s); Push({last}, b, 0.5f); }}
            At(FirstWord, Wait(1), Last(3)) {{ Skip({last}); }}
            Keep({{ "ab", "hello" }}, 6);'''
        more = compiled('Signal t = Along(0, b);\nWhen(t < 0.0f) { Scale(Shared(1), 3.0f * t); }\nAt(FirstWord, Last(2)) { Scale(Head(0, 0), 0.0f); }\nKeep({ "cd" }, 6);', words=words, cases=cases)
        return compiled(body, words=words, cases=cases) + more.removeprefix('pulse 1\n').replace('circuit A', 'circuit B')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        sys.stdout.write(write_tiny(sys.argv[1]))
        sys.exit()
    test_programs()
    test_errors()
    test_layers()
    test_warnings()
    for failure in failures:
        print('FAIL', failure)
    print(f'{done - len(failures)} of {done} passed')
    sys.exit(bool(failures))
