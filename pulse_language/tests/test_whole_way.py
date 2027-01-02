"""The whole way on the tiny models: trace -> Pulse program -> compiled file -> C++ -> engine.
The reference is dq_knock, which takes out the same pieces by its own code and never saw a Pulse file.

    test_whole_way.py BUILD_FOLDER TINY_FOLDER"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'compiler'))
import from_trace  # noqa: E402
import pulse_front  # noqa: E402

BUILD, TINY = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
MODELS, WORDS, MODES = ('fused3', 'split_ties', 'allq8', 'no_ple'), (9, 23, 40), ('decode', 'float32')


def run(*command):
    r = subprocess.run([str(x) for x in command], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=50)
    return r.returncode, [json.loads(line) for line in r.stdout.splitlines() if line.startswith('{')], r.stderr + r.stdout


def one(case):
    model, words, mode, rank, take = case
    name, bad = f'{model}-{words}-{mode}-{rank}-{take}', []
    folder = BUILD / 'way' / name
    folder.mkdir(parents=True, exist_ok=True)
    tokens = folder / 'tokens.txt'
    tokens.write_text(' '.join((TINY / f'{model}.tokens.txt').read_text().split()[:words]))
    gguf = sorted(TINY.glob(f'{model}*.gguf'))[0]
    code, events, out = run(BUILD / 'dq_knock', gguf, tokens, '--seed', 3, '--mode', mode, '--least', 0, '--any-shape')
    if code:
        return name, [f'dq_knock: {out[-300:]}'], None
    source = from_trace.assemble(events, name, rank, take)
    (folder / 'program.pulse').write_text(source)
    (folder / 'program.circuit').write_text(pulse_front.write_circuits(pulse_front.compile_program(source)))
    code, lines, out = run(BUILD / 'pulse_run5', gguf, tokens, folder / 'program.circuit', '--seed', 3, '--mode', mode)
    if code:
        return name, [f'pulse_run: {out[-300:]}'], None
    by = {e['event']: e for e in lines}
    knocks = [e for e in events if e['event'] == 'knock' and e['list'] == rank]
    text, proof = by['text'], by['proof']

    def same(what, moved, margin):
        # both numbers were written with 9 digits
        if moved is None or abs(text['margin'] + moved - margin) > 1e-7 * (1 + abs(text['margin']) + abs(margin)):
            bad.append(f"{what}: {moved} from {text['margin']}, the engine gave {margin}")

    if (text['answer'], text['runner_up'], text['margin']) != (events[0]['a'], events[0]['b'], events[0]['margin']):
        bad.append(f'another text: {text} {events[0]}')
    whole = take == 8                                                   # dq_knock only tests the eight together
    if whole:
        same('together', proof['together'], next(k['margin'] for k in knocks if k['test'] == 'together'))
    for test in ('alone', 'equal_push') if whole else ('alone',):
        field, wanted = test, [k['margin'] for k in knocks if k['test'] == test][:take]
        if len(wanted) != len(proof[field]):
            bad.append(f'{test}: {len(proof[field])} pieces, the engine tested {len(wanted)}')
        for moved, margin in zip(proof[field], wanted):
            same(test, moved, margin)
    if (proof['outcome'] == 'holds') != ('on' in by) or ('on' in by) == ('refused' in by):
        bad.append(f"outcome {proof['outcome']} but lines {list(by)}")
    if 'on' in by:
        same('on', proof['together'], by['on']['margin'])
    if proof['outcome'] != 'untested' and len(proof['draws']) != 5:
        bad.append(f"{len(proof['draws'])} draws")
    if (by['judged']['outcome'], by['judged']['needed'], by['judged']['chance']) != (proof['outcome'], 1, 0.1667):
        bad.append(f"judged {by['judged']}")
    return name, bad, proof['outcome']


def ask(case):
    """a compiled file with questions, no text given: each question as in a run of its own, and the summary counted again here"""
    model, mode = case
    folder, bad = BUILD / 'way' / f'ask-{model}-{mode}', []
    folder.mkdir(parents=True, exist_ok=True)
    gguf, words = sorted(TINY.glob(f'{model}*.gguf'))[0], (TINY / f'{model}.tokens.txt').read_text().split()
    questions, kept = [words[i:i + 9 + i] for i in range(5)], [words[20:31], words[3:14]]
    (folder / 'first.txt').write_text(' '.join(questions[0]))
    code, events, out = run(BUILD / 'dq_knock', gguf, folder / 'first.txt', '--seed', 3, '--mode', mode, '--least', 0, '--any-shape')
    if code:
        return f'ask-{model}-{mode}', [out[-300:]], None
    plain = pulse_front.write_circuits(pulse_front.compile_program(from_trace.assemble(events, 'ask', take=2)))
    asked = plain.replace('end\n', ''.join(f"question {' '.join(q)}\n" for q in questions) + ''.join(f"keep 5 {' '.join(q)}\n" for q in kept) + 'end\n')
    (folder / 'plain.circuit').write_text(plain)
    (folder / 'asked.circuit').write_text(asked)
    code, lines, out = run(BUILD / 'pulse_run5', gguf, folder / 'asked.circuit', '--seed', 3, '--mode', mode)
    if code:
        return f'ask-{model}-{mode}', [out[-300:]], None
    proofs = [e for e in lines if e['event'] == 'proof']
    judged = next(e for e in lines if e['event'] == 'judged')
    if [p['question'] for p in proofs] != [0, 1, 2, 3, 4]:
        bad.append(f'questions {[p["question"] for p in proofs]}')
    for q, proof in zip(questions, proofs):
        (folder / 'one.txt').write_text(' '.join(q))
        _, alone, out = run(BUILD / 'pulse_run5', gguf, folder / 'one.txt', folder / 'plain.circuit', '--seed', 3, '--mode', mode)
        one = next(e for e in alone if e['event'] == 'proof')
        for field in ('first', 'base', 'together', 'doses', 'alone', 'equal_push', 'acting'):
            if one[field] != proof[field]:
                bad.append(f"question {proof['question']}, {field}: {proof[field]}, alone it gives {one[field]}")
    sides = [p['together'] > 0 for p in proofs if p['outcome'] == 'holds']
    held = max(sides.count(True), sides.count(False))
    untested = sum(p['outcome'] == 'untested' for p in proofs)
    outcome = 'holds' if held >= 4 else 'untested' if held + untested >= 4 else 'fails'
    if (judged['outcome'], judged['held'], judged['needed'], judged['questions'], judged['chance']) != (outcome, held, 4, 5, 0.2083):
        bad.append(f'judged {judged}, counted {outcome} {held}')
    answers = [e for e in lines if e['event'] == 'kept']
    for e in answers:
        first = next((i for i, (a, b) in enumerate(zip(e['before'], e['after'])) if a != b), -1)
        if first != e['changed_at'] or len(e['before']) != 5:
            bad.append(f'kept {e}')
    good = outcome == 'holds' and len(answers) == 2 and all(e['changed_at'] < 0 for e in answers)
    if lines[-1]['event'] != ('proven' if good else 'refused'):
        bad.append(f'ended with {lines[-1]}')
    if run(BUILD / 'pulse_run5', gguf, folder / 'plain.circuit', '--seed', 3)[0] == 0:
        bad.append('ran without questions and without a text')
    return f'ask-{model}-{mode}', bad, None


def close(case):
    """questions that only differ in the first word: there a circuit taken from another one of them can hold in all"""
    end, take, wanted = case
    name, bad = f'close-{end}-{take}', []
    folder = BUILD / 'way' / name
    folder.mkdir(parents=True, exist_ok=True)
    gguf, words = sorted(TINY.glob('allq8*.gguf'))[0], (TINY / 'allq8.tokens.txt').read_text().split()
    *questions, own = [[words[i]] + words[6:end] for i in range(6)]
    (folder / 'own.txt').write_text(' '.join(own))
    (folder / 'first.txt').write_text(' '.join(questions[0]))
    code, events, out = run(BUILD / 'dq_knock', gguf, folder / 'own.txt', '--seed', 3, '--mode', 'decode', '--least', 0, '--any-shape')
    if code:
        return name, [out[-300:]], None
    text = pulse_front.write_circuits(pulse_front.compile_program(from_trace.assemble(events, 'close', take=take)))
    text = text.replace('prove', f"between {events[0]['a']} {events[0]['b']}\nprove", 1)
    text = text.replace('end\n', ''.join(f"question {' '.join(q)}\n" for q in questions) + f"keep 4 {' '.join(words[20:31])}\nend\n")
    (folder / 'c.circuit').write_text(text)
    code, lines, out = run(BUILD / 'pulse_run5', gguf, folder / 'first.txt', folder / 'c.circuit', '--seed', 3)
    if code:
        return name, [out[-300:]], None
    by = {e['event']: e for e in lines}                                 # of the proofs, the last question
    first = next(e for e in lines if e['event'] == 'proof')
    if (by['judged']['outcome'], by['judged']['held'], by['kept']['changed_at'] < 0) != ('holds', 5, wanted):
        bad.append(f"{by['judged']} {by['kept']}")
    if ('proven' in by, 'refused' in by, 'on' in by) != (wanted, not wanted, wanted):
        bad.append(f'lines {list(by)}')
    elif wanted and abs(first['base'] + first['together'] - by['on']['margin']) > 1e-6:
        bad.append(f"on gives {by['on']['margin']}, the proof said {first['base']} {first['together']:+}")
    return name, bad, None


if __name__ == '__main__':
    cases = [(m, w, mode, rank, take) for m in MODELS for w in WORDS for mode in MODES for rank in from_trace.CREDITS for take in (8, 2, 1)]
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(one, cases)) + list(pool.map(ask, [(m, mode) for m in MODELS for mode in MODES])) + list(pool.map(close, [(23, 1, True), (16, 3, False)]))
    outcomes = [r[2] for r in results]
    for name, bad, _ in results:
        for text in bad:
            print('FAIL', name, text)
    print(f"{sum(not r[1] for r in results)} of {len(results)} passed; proofs: " + ', '.join(f'{o} {outcomes.count(o)}' for o in ('holds', 'fails', 'untested')))
    sys.exit(any(r[1] for r in results))
