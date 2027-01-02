"""Circuits in a conversation: the chat engine against pulse_run, which reads word by word, on the tiny models.

    test_chat.py BUILD_FOLDER TINY_FOLDER"""
import json
import os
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
SIGNAL = 'Signal s = Along(0, a);\n'
CASES = {
    'weights': 'Remove(1, b);',
    'more': 'Reinforce(0, a, 3.0f);\nRemove(1, b, 2.0f);',
    'always': 'At(Always) { Scale(Shared(1), -2.0f); }',
    'skip': 'At(FirstWord, Last(3)) { Skip(1); }',
    'push': SIGNAL + 'When(s > -0.99f, ToTheEnd) { Push(1, b, 0.8f); }',
    'scale': SIGNAL + 'When(s > -0.99f, Wait(1), Last(2), Fade(2)) { Scale(Head(1, 0), -3.0f); }',
    'stop': 'At(FirstWord, Wait(2)) { EndAnswer(); }',
    'both': 'Remove(1, b);\nAt(FirstWord, ToTheEnd) { Scale(Shared(0), -2.0f); }',
}


class Engine:
    def __init__(self, gguf):
        env = dict(os.environ, OMP_NUM_THREADS='1', CACHE_GB='0')
        self.p = subprocess.Popen([BUILD / 'dq_chat', gguf, '2000', '--any-shape'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
        self.line()

    def line(self):
        return json.loads(self.p.stdout.readline())

    def order(self, text):
        self.p.stdin.write(text + (' model=any' if text.startswith('pulse ') else '') + '\n')  # These circuits do not say their model.
        self.p.stdin.flush()
        return self.line()

    def ask(self, ids, words=WORDS):
        event = self.order(f"ask {words} {STOP} {' '.join(map(str, ids))}")
        self.held, made = event.get('held'), []
        while event['event'] not in ('end', 'error'):
            made += event.get('ids', [])
            event = self.line()
        return made if event['event'] == 'end' else event

    def close(self):
        self.p.stdin.close()
        self.p.wait(10)


def one(model):
    gguf = sorted(TINY.glob(f'{model}*.gguf'))[0]
    keys = read_keys(gguf)
    kind = keys['general.architecture']
    layers = keys[f'{kind}.block_count'] - keys.get(f'{kind}.nextn_predict_layers', 0)
    ids = [int(x) for x in (TINY / f'{model}.tokens.txt').read_text().split()]
    first, more = ids[:12], ids[12:18]
    bad, count, moved = [], 0, 0

    def check(good, what):
        nonlocal count
        count += 1
        if not good:
            bad.append(f'{model}: {what}')

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        words, cases = FakeWords(layers, keys[f'{kind}.embedding_length']), make_directions(folder, layers, keys[f'{kind}.embedding_length'])
        for i, (name, body) in enumerate(CASES.items()):
            (folder / f'{name}.circuit').write_text(compiled(body, words=words, cases=cases).replace('circuit A', f'circuit C{i}'))

        def step_by_step(name, text):
            (folder / f'{name}.txt').write_text(' '.join(map(str, text)))
            r = subprocess.run([BUILD / 'pulse_run', gguf, folder / f'{name}.txt', folder / f'{name}.circuit', '--seed', '3', '--mode', 'decode', '--words', str(WORDS)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
            return {e['when']: e['words'] for e in map(json.loads, filter(lambda x: x.startswith('{'), r.stdout.splitlines())) if e['event'] == 'answer'}

        chat = Engine(gguf)
        plain = chat.ask(first)
        for i, name in enumerate(CASES):
            want, told = step_by_step(name, first), chat.order(f'pulse {folder / name}.circuit')
            check(want['before'] == plain, f'{name}: pulse_run and the chat read different words with nothing in')
            check(told['event'] == 'circuits' and [c['name'] for c in told['circuits']] == [f'C{i}'], f'{name}: {told}')
            got = chat.ask(first)
            check(got == want['in'], f'{name}: {got} is not {want}')
            moved += got != plain
            out = chat.order(f'unpulse C{i}')
            check(out['circuits'] == [] and out['matrices'] == 0, f'{name}: {out}')
            check(chat.ask(first) == plain, f'{name}: the model did not come back')

        # The conversation goes on: only the new words are read, and the ones before stay as they were read.
        whole = first + plain + more
        for i, name in enumerate(CASES):
            chat.ask(first)
            chat.order(f'pulse {folder / name}.circuit')
            got = chat.ask(whole)
            check(chat.held == len(whole) - len(more) - 1, f'{name}: the conversation was read again, {chat.held}')
            if name in ('skip', 'push', 'scale', 'stop'):  # These change nothing before the answer.
                check(got == step_by_step(name, whole)['in'], f'{name}: in the middle of a conversation')
            chat.order('unpulse')
            after = chat.ask(whole + got + more)
            check(isinstance(after, list) and chat.held >= len(whole) - 1, f'{name}: after it came out, {after}')
        fresh = Engine(gguf)
        check(chat.ask(ids[3:20]) == fresh.ask(ids[3:20]), 'a new conversation after all that')

        # The question leaves the thinking open: the chat has to hear it, also in the words that it had already read.
        (folder / 'think.circuit').write_text(compiled('At(FirstWord, Wait(1)) { EndThinking(); }', words=words, cases=cases))
        opened = [3, *first]
        chat.ask(opened[:6])
        chat.order(f"pulse {folder / 'think'}.circuit")
        got = chat.ask(opened)
        check(got == step_by_step('think', opened)['in'] and 4 in got[1:3], f'the end of the thinking: {got}')
        chat.order('unpulse')

        # Only the last word of the question.
        (folder / 'last.circuit').write_text(compiled('Group k = { Head(1, 0), Shared(1) };\nAt(LastWord) { Scale(k, -4.0f); }\nProve(k, Random(5));', words=words, cases=cases).replace('circuit A', 'circuit L'))
        told = chat.order(f"pulse {folder / 'last'}.circuit")
        late = Engine(gguf)
        for text in (f'head 1 0 -4 {len(first) - 1} {len(first)}', f'shared 1 -4 {len(first) - 1} {len(first)}'):
            seen = late.order('plug ' + text)
        got = chat.ask(first)
        check(seen['event'] == 'plugs' and got == late.ask(first), f'the last word: {told} {seen}')
        check(told.get('circuits', [{}])[0].get('last_word') == 2, f'the last word: {told}')
        text = 'measure ' + ' '.join(map(str, first))
        here, there = chat.order(text), late.order(text)
        check(here == there and here['kl'] > 0, f'measure with the last word: {here} {there}')
        late.close()
        chat.order('unpulse L')
        here = chat.order(text)
        check(here['kl'] == 0 and here['same'] == 1, f'measure with nothing in: {here}')

        # With the plugs of the chat, which stay in their own list.
        chat.order('plug shared 0 -2')
        alone = chat.ask(first)
        chat.order(f"pulse {folder / 'always'}.circuit")
        fresh.order('plug shared 0 -2')
        fresh.order('plug shared 1 -2')
        check(chat.ask(first) == fresh.ask(first), 'a circuit and a plug together')
        here, there = chat.order(text), fresh.order(text)
        check(here == there and here['kl'] > 0, f'measure with a circuit and a plug: {here} {there}')
        check(chat.order('unpulse')['circuits'] == [] and chat.order('plugs')['plugs'] == ['shared 0 -2'], 'the plug left with the circuit')
        check(chat.ask(first) == alone, 'the plug alone')
        check(0 < chat.order(text)['kl'] != here['kl'], 'measure with the plug alone')
        chat.order('unplug')

        # What the proof said goes in the file, and the chat tells when a circuit has none for what it is now.
        told = lambda name: next(c for c in chat.order(f'pulse {folder / name}.circuit')['circuits'] if c['name'] == 'J')  # noqa: E731
        never = compiled(SIGNAL + 'When(s > 0.9999f) { EndAnswer(); }\nRemove(1, b, 0.5f);\nKeep({ "ab" }, 1);', words=words, cases=cases).replace('circuit A', 'circuit J')
        weak, strong = never.replace('all 0.5 1', 'all 1e-30 1'), compiled('At(FirstWord) { EndAnswer(); }\nKeep({ "ab" }, 6);', words=words, cases=cases).replace('circuit A', 'circuit J')
        for name, text_in, verdict in (('holds', weak, 'proven'), ('breaks', strong, 'refused')):
            path = folder / f'{name}.circuit'
            path.write_text(text_in)
            check(told(name)['doubt'] == 'never proved', f'{name}: before the proof')
            chat.order('unpulse')
            for _ in range(2):
                r = subprocess.run([BUILD / 'pulse_run', gguf, path, '--seed', '3', '--mode', 'fast'], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
            lines = path.read_text().removeprefix(text_in).splitlines()
            check(r.returncode == 0 and len(lines) == 1 and lines[0].startswith('# judged J ') and lines[0].endswith(f' {verdict} {gguf.name}'), f'{name}: {lines} {r.stderr[-200:]}')
            check(told(name)['doubt'] == ('' if verdict == 'proven' else 'refused by its proof'), f'{name}: after the proof')
            chat.order('unpulse')
        good = (folder / 'holds.circuit').read_text()
        (folder / 'changed.circuit').write_text(good.replace('all 1.00000000e-30 1', 'all 1 1').replace('all 1e-30 1', 'all 1 1'))
        check(told('changed')['doubt'] == 'changed after its proof', 'a strength changed by hand')
        shared = chat.order(f"pulse {folder / 'weights'}.circuit")['circuits']
        check([c['sharing'] for c in shared] == [['C0'], ['J']], f'two circuits in one layer: {shared}')
        chat.order('unpulse')
        (folder / 'other.circuit').write_text(good.replace(gguf.name, 'another model.gguf'))
        check(told('other')['doubt'] == 'proved only in another model.gguf', 'proved in another model')
        check(chat.order('unpulse')['circuits'] == [], 'all out')

        # Two at once, out in the other order; what is refused leaves nothing.
        chat.order(f"pulse {folder / 'weights'}.circuit")
        chat.order(f"pulse {folder / 'push'}.circuit")
        check(chat.order(f"pulse {folder / 'push'}.circuit")['event'] == 'error', 'twice the same')
        check([c['name'] for c in chat.order('circuits')['circuits']] == ['C0', 'C4'], 'two circuits')
        check(chat.order(text)['event'] == 'error', 'measure does not know the rules, and has to say so')
        chat.order('unpulse C0')
        check(chat.ask(first) == step_by_step('push', first)['in'], 'the one that stayed')
        check(chat.order('unpulse C0')['event'] == 'error' and chat.order('unpulse C4')['circuits'] == [], 'out')
        two = (folder / 'weights.circuit').read_text()
        (folder / 'half.circuit').write_text(two + (folder / 'skip.circuit').read_text().removeprefix('pulse 1\n').replace('skip 1', 'skip 99'))
        check(chat.order(f"pulse {folder / 'half'}.circuit")['event'] == 'error', 'a layer that the model does not have')
        check(chat.order(f"pulse {folder / 'nothing'}.circuit")['event'] == 'error', 'no file')
        check(chat.order('circuits') == {'event': 'circuits', 'circuits': [], 'matrices': 0} and chat.ask(first) == plain, 'something was left')
        for engine in (chat, fresh):
            engine.close()
    return count, bad, moved


with ThreadPoolExecutor(4) as pool:
    done = list(pool.map(one, ('fused3', 'split_ties', 'allq8', 'no_ple')))
failures = [x for _, bad, _ in done for x in bad]
moved, asked = sum(m for *_, m in done), len(done) * len(CASES)
if moved * 2 < asked:
    failures.append(f'only {moved} of {asked} circuits changed the answer')
for x in failures[:12]:
    print('FAIL', x[:500])
total = sum(n for n, *_ in done)
print(f'{total - len(failures)} of {total} passed, {moved} of {asked} changed the answer')
sys.exit(bool(failures))
