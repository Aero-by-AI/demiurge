"""Tests of the language, without a model: programs, errors, programs assembled from the real traces, the examples of the page
and the old tests of the Linguagem tab over the extended compiler.    test_language.py [FOLDER]   also leaves the .circuit files there

Programs, errors and broken sources need nothing else and run in a clean clone. The others read data that is not in the repository,
and each one is skipped, with its reason, when its data is not there:
    vocab/qwen4.gguf           the vocabulary: a copy of the model's GGUF (the first file is enough, no weight is read)
    cases/, docs/              the directions measured in the model and the pages of the language
    ../answer_trace/runs/, ../answer_trace/texts/    the traces and the texts measured on the engine
    ../../tests.py             the tests of the Linguagem tab of live-weights"""
import contextlib
import io
import json
import math
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'compiler'))
import from_pulso  # noqa: E402
import from_trace  # noqa: E402
import pulse_front as pulse  # noqa: E402
import signals  # noqa: E402, F401  as pulse.py does
import memory  # noqa: E402, F401
from directions import Directions  # noqa: E402
from words import Words  # noqa: E402

RUNS, TESTS_PY = HERE.parent / 'answer_trace' / 'runs', HERE.parents[1] / 'tests.py'
TEXTS, VOCAB = HERE.parent / 'answer_trace' / 'texts', HERE / 'vocab' / 'qwen4.gguf'
WORDS = CASES = None                                                    # read by load_model, only for the tests that use them
done, failures = 0, []


def load_model():
    global WORDS, CASES
    if WORDS is None:
        WORDS = Words(VOCAB)
        CASES = Directions(HERE / 'cases', WORDS.layers, WORDS.hidden)


def check(good, what):
    global done
    done += 1
    if not good:
        failures.append(what)


def compiled(source):
    if WORDS is None:                                                   # no model here: enough for programs without questions and concepts
        return pulse.write_circuits(pulse.compile_program(source))
    return pulse.write_circuits(pulse.compile_program(source, dict(layers=WORDS.layers, regions=CASES.names)), WORDS, CASES)


def wrong(source, part, line):
    res, plan = pulse.check_program(source)
    errors = [f"line {e['linha']}: {e['msg']} ({e['dica']})" for e in res['erros']]
    check(plan is None and len(errors) == 1 and part in errors[0] and errors[0].startswith(f'line {line}:'), f'wanted "{part}" on line {line}, came {errors}\n{source}')


def in_circuit(body, top=''):
    return f'{top}Circuit A\n{{\n{body}\n}}\n'


KEY = 'Group key = { Expert(3, 7), Head(2, 1), Shared(0) };\n'
OFF = 'At(LastWord) { Scale(key, 0.0f); }\n'
PROVE = 'Prove(key, Random(5));'


def test_programs():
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
    check(len(plan['regras']) == 1 and len(plan['circuitos']) == 1, 'weights and circuit in one program')
    check(plan['avisos'][0][1] == '{ Expert(3, 7), Head(2, 1), Shared(0) } Expert(1, 2) Random(5)', f"Print: {plan['avisos']}")
    check(pulse.compile_program('void Main() { Answer("q", "a"); }').get('circuitos') is None, 'only weights')
    check(compiled(in_circuit(KEY + OFF + PROVE) + in_circuit(KEY + OFF + PROVE).replace('Circuit A', 'Circuit B')).count('circuit') == 2, 'two circuits')


ASK = 'Samples ask = { "a?", "b?", "c?", "d?" };\n'
OVER = 'Prove(key, Random(5), ask);\n'


def test_questions(folder):
    texts = json.loads((TEXTS / 'questions.json').read_text(encoding='utf-8'))
    for q in texts:                                                     # the same numbers of the texts already measured on the engine
        check(' '.join(map(str, WORDS.ask(q['text']))) == ' '.join((TEXTS / 'ids' / f"{q['name']}.txt").read_text().split()), f"{q['name']}: other numbers")
    check(len(texts) > 90, 'the measured texts are missing')
    source = in_circuit(KEY + 'Between("Camb", "Can");\n' + OFF + OVER + 'Keep({ "e?" }, 3);\nKeep({ "f?" });', ASK)
    text = compiled(source)
    line = lambda what, q: f"{what} {' '.join(map(str, WORDS.ask(q)))}\n"  # noqa: E731
    check(text == 'pulse 1\ncircuit A\nbetween 88343 6503\nstop 248046\nprove key 5\nlast_word expert 3 7 0\nlast_word head 2 1 0\nlast_word shared 0 0\n'
          + ''.join(line('question', q) for q in ('a?', 'b?', 'c?', 'd?')) + line('keep 3', 'e?') + line('keep 24', 'f?') + 'end\n', f'questions: {text}')
    if folder:
        (folder / 'questions.circuit').write_text(text, encoding='utf-8', newline='\n')
    check(pulse.needs_words(pulse.compile_program(source)) and not pulse.needs_words(pulse.compile_program(in_circuit(KEY + OFF + PROVE))), 'when the model is needed')
    check(compiled(in_circuit(KEY + OFF + 'Prove(key, Random(5), { "a?", "b?", "c?", "d?" });')).count('question') == 4, 'questions written in place')
    wrong(in_circuit(KEY + OFF + 'Prove(key, Random(5), { "a?", "b?" });'), 'at least 4, not 2', 5)
    wrong(in_circuit(KEY + OFF + 'Prove(key, Random(5), { "a?", "b?", "c?", "a?" });'), "'a?' is twice", 5)
    wrong(in_circuit(KEY + OFF + OVER + 'Keep({ "x?", "b?" });', ASK), "'b?' is also a question of the proof on line 6", 7)
    wrong(in_circuit(KEY + OFF + OVER + 'Keep({ "x?" });\nKeep({ "x?" });', ASK), "'x?' is twice", 8)
    wrong(in_circuit(KEY + OFF + OVER + 'Keep({ "x?" }, 0);', ASK), 'from 1 to 200', 7)
    wrong(in_circuit(KEY + OFF + OVER + 'Keep("x?");', ASK), 'expected Samples', 7)
    wrong(in_circuit(KEY + 'Between("a", "a");\n' + OFF + OVER, ASK), 'two different words', 5)
    wrong(in_circuit(KEY + 'Between("a", "b");\nBetween("a", "c");\n' + OFF + OVER, ASK), 'already has a Between on line 5', 6)
    wrong(in_circuit(KEY + 'At(LastWord) { Between("a", "b"); }\n' + OFF + OVER, ASK), 'Between goes outside At', 5)
    wrong(in_circuit(KEY + 'At(LastWord) { Keep(ask); }\n' + OFF + OVER, ASK), 'Keep goes outside At', 5)
    wrong('void Main() { Keep({ "a?" }); }', 'only works inside a Circuit', 1)
    wrong(in_circuit('Group a = { Head(1, 0) };\nGroup b = { Head(1, 1) };\nAt(LastWord) { Scale(a + b, 0.5f); }\nProve(a, Random(5), ask);\nProve(b, Random(5));', ASK), 'either all the proofs', 8)
    try:
        compiled(in_circuit(KEY + 'Between("Camberra", "Can");\n' + OFF + PROVE))
        check(False, 'a word in two parts was accepted')
    except pulse.SourceError as e:
        check(str(e) == "line 4: this model writes 'Camberra' in 2 parts and Between compares one (the first part is 'Camb')", str(e))


def test_weights(folder):
    """what stays in the weights while the circuit is in"""
    name = '20261225-211100'
    bend = f'Concept wrong = Region("{name}");\n'
    text = compiled(in_circuit('Remove(3, wrong);\nReinforce(4, wrong, 0.5f);\nAt(Always) { Scale(Expert(3, 7), 0.5f); }', bend))
    lines = [line.split() for line in text.splitlines() if not line.startswith('stop ')]
    check([line[:5] for line in lines[2:5]] == [['always', 'expert', '3', '7', '0.5'], ['remove', '3', 'all', '1', '1'], ['remove', '4', 'all', '-0.5', '1']] and len(lines) == 6, f'weights: {[x[:5] for x in lines]}')
    raw = (HERE / 'cases' / f'{name}.npy').read_bytes()[-4 * 40 * 2048:]
    for line, layer in zip(lines[3:5], (3, 4)):
        mine, its = struct.unpack('>2048f', bytes.fromhex(line[5])), struct.unpack_from('<2048f', raw, layer * 8192)
        size = math.hypot(*its)
        check(all(abs(m - v / size) < 1e-7 for m, v in zip(mine, its)), f'direction of layer {layer}')
    whole = in_circuit(KEY + 'Remove(3, wrong);\n' + OFF + OVER + 'Keep({ "e?" });', ASK + bend)
    check([w for w in re.findall(r'^\w+', compiled(whole), re.M) if w in ('remove', 'prove', 'keep')] == ['remove', 'prove', 'keep'], 'ablation, proof and answers to keep in one circuit')
    if folder:
        (folder / 'weights.circuit').write_text(compiled(whole), encoding='utf-8', newline='\n')
    plan = pulse.compile_program('void Main() { Remove(5, c); }\nConcept c = Region("x");\n' + in_circuit('Remove(3, c);'))
    check([o['camada'] for o in plan['camadas']] == [5] and [o['camada'] for o in plan['circuitos'][0]['layers']] == [3], 'Main and the circuit keep their own layers')
    concept = 'Concept c = Region("x");\n'
    wrong(in_circuit('Remove(48, c);', concept), 'layer 48 does not exist', 4)
    two = concept + 'Concept d = Region("y");\n'
    wrong(in_circuit('Route(48, c, d);', two), 'layer 48 does not exist', 5)
    wrong(in_circuit('Route(3, c, c);', two), 'needs two different concepts', 5)
    wrong(in_circuit('Route(3, c, d, 4.0f);', two), 'out of range', 5)
    wrong(in_circuit('At(Always) { Route(3, c, d); }', two), 'Route goes outside At', 5)
    wrong(two + 'void Main() { Route(3, c, d); }', 'only works inside a Circuit', 3)
    name = CASES.names[0]
    lines = compiled('Concept c = Region("%s");\nConcept d = -1.0f * c;\n' % name + in_circuit('Route(3, c, d, 0.5f);\nRemove(3, c);')).splitlines()
    bits = [pulse.write_bits(CASES.mix({name: sign}, 3)) for sign in (1, -1)]
    check([x for x in lines if x[:4] in ('rout', 'remo')] == [f'route 3 all 0.5 1 {bits[1]} {bits[0]}', f'remove 3 all 1 1 {bits[0]}'], 'a route, then the way it had goes out')
    wrong(in_circuit('Remove(3, c, 9.0f);', concept), 'out of range', 4)
    wrong(in_circuit('At(Always) { Remove(3, c); }', concept), 'Remove goes outside At', 4)
    wrong(in_circuit('At(Always) { Scale(Head(1, 1), 0.0f); }\nProve(Head(1, 1), Random(5));'), 'changed At(Always) and a proof is only of the last word', 4)
    wrong(in_circuit('At(Always) { Scale(Head(1, 1), 0.0f); }\nAt(LastWord) { Scale(Head(1, 1), 0.5f); }'), 'already changed on line 3', 4)
    for source, part in ((bend.replace(name, 'nothing') + in_circuit('Remove(3, wrong);'), 'there is no region "nothing"'), (bend + in_circuit('Remove(40, wrong);'), 'Layer goes from 0 to 39'),
                         ('Concept a = Region("%s");\nConcept b = a - 0.9999999999f * a;\n' % name + in_circuit('Remove(3, b);'), 'has no direction in layer 3')):
        try:
            compiled(source)
            check(False, f'accepted: {part}')
        except pulse.SourceError as e:
            check(part in str(e), str(e))
    try:
        Directions(HERE / 'cases', 48, 2560).get(name, 0)
        check(False, 'took directions of another model')
    except ValueError as e:
        check('measured in another model: 40 layers of 2048, this one has 48 of 2560' in str(e), str(e))
    source = from_pulso.assemble(HERE / 'cases' / f'{name}.json')
    case = json.loads((HERE / 'cases' / f'{name}.json').read_text(encoding='utf-8'))
    made = [(int(a), float(b)) for a, b in re.findall(r'^remove (\d+) all (\S+) 1 ', compiled(source), re.M)]
    check(made == [(a['camada'], case['dose'] * (1 if a['modo'] == 'afrouxar' else -1)) for a in case['ajuste']] and len(made) == 5, f'case of the Pulso: {made}')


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


def test_traces(folder):
    """every real trace of the Qwen4: the assembled program compiles to the pieces that the engine itself listed"""
    good = barred = 0
    for path in sorted(RUNS.glob('*.jsonl')):
        events = from_trace.read_trace(path)
        if events[0]['event'] == 'barred':
            barred += 1
            try:
                from_trace.assemble(events, path.stem)
                check(False, f'{path.stem}: a barred trace gave a program')
            except from_trace.TraceError:
                pass
            continue
        for rank in from_trace.CREDITS:
            source = from_trace.assemble(events, path.stem, rank)
            listed = next(e['pieces'] for e in events if e['event'] == 'list' and e['list'] == rank)
            wanted = [f"{'head' if 'head' in k else k} {layer}{'' if k == 'shared' else f' {i}'} 0" for k, layer, i, *_ in listed]
            text = compiled(source)
            check(re.findall(r'last_word (.*)', text) == wanted, f'{path.stem} {rank}: not the pieces of the list')
            check('// Measured' in source, f'{path.stem} {rank}: lost the measure')
            good += 1
            if folder:
                (folder / f'{path.stem}.{rank}.circuit').write_text(text, encoding='utf-8', newline='\n')
    print(f'{good} programs assembled from real traces, {barred} barred traces refused')
    check(good > 80, 'the real traces are missing')
    events = from_trace.read_trace(RUNS / 'd-fact1.jsonl')
    for changed in (dict(take=3), dict(strength=0.5)):
        check('Measured' not in from_trace.assemble(events, 'd-fact1', **changed), f'claims a measure that was not made: {changed}')
    check(from_trace.make_name('7 x') == 'Trace7X', 'name that starts with a digit')


def test_page():
    """blocks ```pulse compile; blocks ```pulse-error give the message written in their first line"""
    for page in sorted((HERE / 'docs').glob('*.md')):
        blocks = re.findall(r'```(pulse|pulse-error)\n(.*?)```', page.read_text(encoding='utf-8'), re.S)
        check(blocks, f'{page.name} has no example')
        for kind, source in blocks:
            res, _ = pulse.check_program(source)
            said = '; '.join(f"line {e['linha']}: {e['msg']}" + (f" ({e['dica']})" if e['dica'] else '') for e in res['erros'])
            wanted = '' if kind == 'pulse' else source.split('\n', 1)[0].removeprefix('// ')
            check(said == wanted, f'{page.name}: wanted "{wanted}", came "{said}"\n{source}')
        outputs = re.findall(r'```pulse\n([^`]*?)```\s+[^`]*?```circuit\n(.*?)```', page.read_text(encoding='utf-8'), re.S)
        for source, text in outputs:
            check(compiled(source) == text, f'{page.name}: the compiled file shown is not the real one')


def test_old_language():
    """the tests of the Linguagem tab, as they are in tests.py, over the extended compiler"""
    text = TESTS_PY.read_text(encoding='utf-8')
    start = text.index('def teste_ling_frente():')
    code = text[start:text.index('\n# =====', start)]
    space, before, out = {}, sys.modules.get('tabs'), io.StringIO()
    exec(compile(code, 'teste_ling_frente', 'exec'), space)
    sys.modules['tabs'] = pulse.base
    try:
        with contextlib.redirect_stdout(out):
            space['teste_ling_frente']()
    except SystemExit:
        pass
    finally:
        sys.modules.pop('tabs')
        if before:
            sys.modules['tabs'] = before
    print('old language:', out.getvalue().strip()[-300:])
    check('testes passaram' in out.getvalue(), 'the old language changed')


if __name__ == '__main__':
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if target:
        target.mkdir(parents=True, exist_ok=True)
    if VOCAB.exists():
        load_model()
    model = [VOCAB, HERE / 'cases']
    skipped = 0
    for test, needs, given in ((test_programs, [], ()), (test_questions, model + [TEXTS / 'questions.json'], (target,)), (test_weights, model, (target,)),
                               (test_errors, [], ()), (test_broken_sources, [], ()), (test_traces, model + [RUNS / 'd-fact1.jsonl'], (target,)),
                               (test_page, model + [HERE / 'docs'], ()), (test_old_language, [TESTS_PY], ())):
        missing = [str(p) for p in needs if not p.exists()]
        if missing:
            skipped += 1
            print(f"SKIPPED {test.__name__}: not here: {', '.join(missing)}")
        else:
            test(*given)
    for failure in failures:
        print('FAIL', failure)
    print(f'{done - len(failures)} of {done} passed' + (f', {skipped} groups of tests skipped for data that is not here (see the top of this file)' if skipped else ''))
    sys.exit(bool(failures))
