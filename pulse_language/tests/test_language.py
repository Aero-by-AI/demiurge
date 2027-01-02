"""Tests of the language, without a model: programs, errors and broken sources.    test_language.py [FOLDER]   also leaves the .circuit files there"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'compiler'))
import from_trace  # noqa: E402
import pulse_front as pulse  # noqa: E402
import signals  # noqa: E402, F401  as pulse.py does
import memory  # noqa: E402, F401

done, failures = 0, []


def check(good, what):
    global done
    done += 1
    if not good:
        failures.append(what)


def compiled(source):
    return pulse.write_circuits(pulse.compile_program(source))


def wrong(source, part, line):
    res, plan = pulse.check_program(source)
    errors = [f"line {e['line']}: {e['message']} ({e['hint']})" for e in res['errors']]
    check(plan is None and len(errors) == 1 and part in errors[0] and errors[0].startswith(f'line {line}:'), f'wanted "{part}" on line {line}, came {errors}\n{source}')


def in_circuit(body, top=''):
    return f'{top}Circuit A\n{{\n{body}\n}}\n'


KEY = 'Group key = { Expert(3, 7), Head(2, 1), Shared(0) };\n'
OFF = 'At(LastWord) { Scale(key, 0.0f); }\n'
PROVE = 'Prove(key, Random(5));'


def test_programs():
    class Tokens:
        def cut(self, text):
            return [9] if text == 'yes' else [1, 2]

        def ask(self, text):
            return [ord(text)]

    source = in_circuit(KEY + OFF + 'Prove(key, Random(5, 2), { "a", "b", "c", "d" }, "yes");')
    single = pulse.compile_program(in_circuit(KEY + OFF + 'Prove(key, Random(19), "yes");'))
    check(pulse.needs_words(single) and 'target 9' in pulse.write_circuits(single, Tokens()), 'target on the supplied text')
    result = pulse.write_circuits(pulse.compile_program(source), Tokens())
    check('prove key 39\ntarget 9\n' in result, result)
    wrong(source.replace('5, 2', '5, 0'), 'attempts', 5)
    wrong(source.replace('5, 2', '5, 51'), 'attempts', 5)
    try:
        pulse.write_circuits(pulse.compile_program(source.replace('yes', 'two words')), Tokens())
        check(False, 'accepted a split target')
    except pulse.SourceError as e:
        check('one target token' in str(e), str(e))
    warnings = pulse.compile_program(in_circuit('Memory u = Remember(64);\nMemory m = Remember(64);\nAt(WakeUp) { Fire(m); }')).get('warnings', [])
    check(len(warnings) == 1 and warnings[0][0] == 3 and 'never used' in warnings[0][1], str(warnings))
    plain = 'pulse 1\ncircuit A\nprove key 5\nlast_word expert 3 7 0\nlast_word head 2 1 0\nlast_word shared 0 0\nend\n'
    check(compiled(in_circuit(KEY + OFF + PROVE)) == plain, 'plain')
    check(compiled(in_circuit(KEY + PROVE + OFF)) == plain, 'the proof may come first')
    check(compiled(in_circuit(OFF + PROVE, KEY)) == plain, 'global group')
    check(compiled(in_circuit('Group key = {};\nfor (int i = 0; i < 3; i++) { key += Head(1, i); }\n' + OFF + PROVE)).count('last_word head 1') == 3, 'group made in a loop')
    check('last_word expert 1 2 0.300000012' in compiled(in_circuit('At(LastWord) Scale(Expert(1, 2), 0.3f);\nProve(Expert(1, 2), Random(9));')), 'one piece, strength as the engine keeps it')
    check('prove group 9' in compiled(in_circuit('At(LastWord) Scale(Expert(1, 2), 0.3f);\nProve(Expert(1, 2), Random(9));')), 'proof without a name')
    check(' -1\n' in compiled(in_circuit(KEY + 'At(LastWord) { Scale(key, -1); }' + PROVE)), 'whole number as strength')
    helper = 'void TurnOff(Group g)\n{\n\tScale(g, 0.0f);\n}\n'
    check(compiled(in_circuit(KEY + 'At(LastWord) { TurnOff(key); }\n' + PROVE, helper)) == plain, 'function called by the circuit')
    two = in_circuit('Group a = { Head(1, 0) };\nGroup b = { Head(1, 1) };\nAt(LastWord) { Scale(a + b, 0.5f); }\nProve(a, Random(5));\nProve(b, Random(7));')
    check(compiled(two) == 'pulse 1\ncircuit A\nprove a 5\nlast_word head 1 0 0.5\nprove b 7\nlast_word head 1 1 0.5\nend\n', 'two proofs')
    plan = pulse.compile_program('void Main() { Answer("q", "a"); }\n' + in_circuit(KEY + OFF + PROVE + '\nPrint(key, Expert(1, 2), Random(5));'))
    check(len(plan['rules']) == 1 and len(plan['circuits']) == 1, 'weights and circuit in one program')
    check(plan['notes'][0][1] == '{ Expert(3, 7), Head(2, 1), Shared(0) } Expert(1, 2) Random(5)', f"Print: {plan['notes']}")
    check(pulse.compile_program('void Main() { Answer("q", "a"); }').get('circuits') is None, 'only weights')
    check(compiled(in_circuit(KEY + OFF + PROVE) + in_circuit(KEY + OFF + PROVE).replace('Circuit A', 'Circuit B')).count('circuit') == 2, 'two circuits')


def test_errors():
    wrong(in_circuit(KEY + OFF), 'Expert(3, 7) is changed but never proved', 4)
    wrong(in_circuit(KEY + PROVE), 'changes nothing', 1)
    wrong(in_circuit(''), 'changes nothing', 1)
    wrong(in_circuit(KEY + OFF + 'Prove(Expert(3, 7), Random(5));'), 'Head(2, 1) is changed but never proved', 4)
    wrong(in_circuit(KEY + OFF + PROVE + '\nProve(Expert(9, 9), Random(5));'), 'Expert(9, 9) is proved here but the circuit does not change it', 6)
    wrong(in_circuit(KEY + OFF + PROVE + '\nProve(Shared(0), Random(5));'), 'Shared(0) already has a proof on line 5', 6)
    wrong(in_circuit(KEY + OFF + 'Prove(key, Random(4));'), 'from 5 to 1000', 5)
    wrong(in_circuit(KEY + OFF + 'Prove(key, 5);'), 'write Random(5)', 5)
    wrong(in_circuit(KEY + 'Scale(key, 0.0f);\n' + PROVE), 'Scale needs a moment', 4)
    wrong(in_circuit(KEY + 'At(LastWord) { Scale(key, 1.0f); }\n' + PROVE), 'as they are', 4)
    wrong(in_circuit(KEY + 'At(LastWord) { Scale(key, 1.00000000001f); }\n' + PROVE), 'as they are', 4)
    wrong(in_circuit(KEY + f'At(LastWord) {{ Scale(key, 1{"0" * 40}.0f); }}\n' + PROVE), 'too big', 4)
    wrong(in_circuit(KEY + OFF + 'At(LastWord) { Scale(Shared(0), 2.0f); }\n' + PROVE), 'already changed on line 4', 5)
    wrong(in_circuit(KEY + 'At(LastWord) { At(LastWord) { Scale(key, 0.0f); } }\n' + PROVE), 'already inside', 4)
    wrong(in_circuit(KEY + 'At(LastWord) { Scale(key, 0.0f); Prove(key, Random(5)); }'), 'Prove goes outside At', 4)
    wrong(in_circuit(KEY + 'At(SecondWord) { Scale(key, 0.0f); }\n' + PROVE), 'expected LastWord, FirstWord or Always', 4)
    wrong(in_circuit('Group key = { Expert(3, 7), Expert(3, 7) };\n' + OFF + PROVE), 'twice in this Group', 3)
    wrong(in_circuit('Group key = { Expert(3, 7) };\nkey += Expert(3, 7);\n' + OFF + PROVE), 'twice in this Group', 4)
    wrong(in_circuit('Group key = {};\n' + OFF + PROVE), 'this Group is empty', 4)
    wrong(in_circuit('Group key = { 3 };\n' + OFF + PROVE), 'expected Piece but found int', 3)
    wrong(in_circuit('Group key = 3;\n' + OFF + PROVE), 'expected Group but found int', 3)
    wrong(in_circuit('Group key = { Expert(0 - 1, 7) };\n' + OFF + PROVE), 'does not exist', 3)
    wrong(in_circuit('Group key = { Expert(3) };\n' + OFF + PROVE), "'Expert' takes 2 values but got 1", 3)
    wrong(in_circuit(KEY + OFF + PROVE + '\nAnswer("q", "a");'), 'move it to Main', 6)
    wrong('void Main() { Answer("q", "a"); Prove(Expert(1, 1), Random(5)); }', 'only works inside a Circuit', 1)
    wrong('void Main() { Answer("q", "a"); At(LastWord) { } }', 'only works inside a Circuit', 1)
    wrong(in_circuit(KEY + OFF + PROVE) + in_circuit(KEY + OFF + PROVE), "already a circuit 'A'", 7)
    wrong(in_circuit(KEY + OFF + PROVE).replace('Circuit A', 'Circuit Scale'), 'already has another use', 1)
    wrong('void main() { }\n' + in_circuit(KEY + OFF + PROVE), "rename 'main'", 1)
    wrong('void Main()\n{\nCircuit A { }\n}\n', 'goes outside', 3)
    wrong(in_circuit(KEY + 'while (true) { }\n' + OFF + PROVE), 'never ends', 4)
    question = 'Situation s = { "a", "b" };\n'
    wrong(in_circuit(KEY + 'if (In(s)) { StartWith("x"); }\n' + OFF + PROVE, question), 'a Condition cannot be inside a Circuit yet', 5)


def test_broken_sources():
    """any damaged piece of a program gives a plan or a list of errors, never another exception"""
    source = in_circuit(KEY + OFF + PROVE, 'Group g = { Head(1, 1) };\n')
    for i in range(len(source)):
        for text in (source[:i], source[:i] + source[i + 1:], source[:i] + ' } ' + source[i:], source[:i] + ' ( ' + source[i:]):
            pulse.check_program(text)
    check(True, 'broken sources')


if __name__ == '__main__':
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if target:
        target.mkdir(parents=True, exist_ok=True)
    for test in (test_programs, test_errors, test_broken_sources):
        test()
    for failure in failures:
        print('FAIL', failure)
    print(f'{done - len(failures)} of {done} passed')
    sys.exit(bool(failures))
