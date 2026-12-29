"""Circuits with rules in the program that a person runs: compiler -> .circuit -> pulse_run -> tiny model.
What each rule does inside the engine is asked in tests/signals; here, that the program puts it in, takes it out and judges it.

    test_rules_run.py BUILD_FOLDER TINY_FOLDER"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / 'compiler'), str(HERE / 'tests' / 'signals')]
from test_signals import FakeWords, compiled, make_directions  # noqa: E402
from words import read_keys  # noqa: E402

BUILD, TINY = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
STOP, WORDS = FakeWords.stop, 12
NEVER = 'Signal s = Along(0, a);\nWhen(s > 0.9999f) { EndAnswer(); }\n'


def one(case):
    model, mode = case
    gguf = sorted(TINY.glob(f'{model}*.gguf'))[0]
    keys = read_keys(gguf)
    kind = keys['general.architecture']
    layers = keys[f'{kind}.block_count'] - keys.get(f'{kind}.nextn_predict_layers', 0)
    text = (TINY / f'{model}.tokens.txt').read_text().split()
    bad, count, refused = [], 0, 0

    def check(good, what):
        nonlocal count
        count += 1
        if not good:
            bad.append(f'{model} {mode}: {what}')

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        words, cases = FakeWords(layers, keys[f'{kind}.embedding_length']), make_directions(folder, layers, keys[f'{kind}.embedding_length'])

        def run(body, size=12, change=None):
            source = compiled(body, words=words, cases=cases)
            (folder / 'x.circuit').write_text(change(source) if change else source)
            (folder / 'x.txt').write_text(' '.join(text[:size]))
            r = subprocess.run([BUILD / 'pulse_run', gguf, folder / 'x.txt', folder / 'x.circuit', '--seed', '3', '--mode', mode, '--words', str(WORDS)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
            events = [json.loads(line) for line in r.stdout.splitlines() if line.startswith('{')]
            return r.returncode, events, {e['when']: e for e in events if e['event'] == 'answer'}

        def comes_and_goes(name, answers, matrices=0):
            check([answers[w]['matrices'] for w in ('before', 'in', 'out')] == [0, matrices, 0] and [answers[w]['rules'] for w in ('before', 'in', 'out')] == [0, 1, 0], f'{name}: in and out')
            check(answers['before']['words'] == answers['out']['words'], f'{name}: the model did not come back')

        for wait in (0, 2):
            code, events, a = run(f'At(FirstWord, Wait({wait})) {{ EndAnswer(); }}')
            comes_and_goes('stop', a)
            check(a['in']['words'] == [*a['before']['words'][:wait], STOP], f'stop after {wait}: {a}')
        code, events, a = run('Remove(1, b);\nAt(FirstWord) { EndAnswer(); }')
        comes_and_goes('weights and rule', a, 2)
        check(a['in']['words'] == [STOP], 'weights and rule')

        for take in (3, WORDS):
            code, events, a = run(f'At(FirstWord, Last({take})) {{ Skip(1); }}')
            comes_and_goes('skip', a)
            check((a['before']['skipped'], a['in']['skipped'], a['out']['skipped']) == (0, min(take, len(a['in']['words'])), 0), f'skip {take}: {a}')

        # A question of one word is all answer: from the first word on is the same as always.
        rule, always = (run(f'{when} {{ Scale(Shared(1), -2.0f); }}', 1)[2] for when in ('At(FirstWord)', 'At(Always)'))
        check(rule['in']['words'] == always['in']['words'], 'from the first word is not always')

        code, events, a = run('At(FirstWord) { EndAnswer(); }\nKeep({ "ab" }, 6);')
        kept = [e for e in events if e['event'] == 'kept']
        check(len(kept) == 1 and kept[0]['changed_at'] == 0 and kept[0]['after'] == [STOP] and events[-1]['event'] == 'refused', f'an answer to keep that a rule changes: {events[-2:]}')
        code, events, a = run(NEVER + 'Keep({ "ab" }, 6);')
        check([e['event'] for e in events[-3:]] == ['kept', 'proven', 'on'] and events[-3]['changed_at'] == -1 and events[-1]['margin'] == events[0]['margin'], f'a rule that never holds: {events[-3:]}')

        # Two circuits in the file: nothing of the first one is left for the second.
        code, events, a = run(NEVER + 'Keep({ "ab" }, 6);', change=lambda t: t + t.removeprefix('pulse 1\n').replace('circuit A', 'circuit B'))
        rules = [(e['circuit'], e['when'], e['rules']) for e in events if e['event'] == 'answer']
        check(rules == [(c, w, n) for c in 'AB' for w, n in (('before', 0), ('in', 1), ('out', 0))], f'two circuits: {rules}')

        # The proof is the one of the circuit without the rule.
        for piece in ('Shared(0)', 'Shared(1)', 'Head(1, 0)'):
            proved = f'At(LastWord) {{ Scale({piece}, 0.0f); }}\nProve({piece}, Random(5));\n'
            seen = [[e for e in run(more + proved)[1] if e['event'] in ('proof', 'judged', 'proven', 'refused', 'on')] for more in ('', NEVER)]
            check(seen[0] == seen[1] and len(seen[0]) >= 3, f'proof of {piece}: {seen}')
            refused += seen[0][-1]['event'] == 'refused'

        code, events, a = run('At(FirstWord) { Skip(1); }', change=lambda t: t.replace('skip 1', f'skip {layers}'))
        check(code and not a, 'a layer that the model does not have')
    return count, bad, refused


with ThreadPoolExecutor(3) as pool:
    done = list(pool.map(one, [(m, s) for m in ('fused3', 'split_ties', 'allq8', 'no_ple') for s in ('decode', 'float32')]))
failures = [x for _, bad, _ in done for x in bad]
if not sum(refused for *_, refused in done):
    failures.append('no proof was refused, so the judge was not tried')
for x in failures[:8]:
    print('FAIL', x[:400])
total = sum(n for n, *_ in done)
print(f'{total - len(failures)} of {total} passed')
sys.exit(bool(failures))
