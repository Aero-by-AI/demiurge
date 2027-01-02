"""The circuit of a memory: the words of the language, and the chat engine with other circuits in while it is made and fired.
test_memory.py BUILD_FOLDER TINY_FOLDER"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE / 'compiler'), str(HERE / 'tests' / 'signals')]
from test_signals import FakeWords, compiled, make_directions  # noqa: E402
import pulse_front as pulse  # noqa: E402
import memory  # noqa: E402, F401
from words import read_keys  # noqa: E402

BUILD, TINY = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
done, failures = 0, []


def check(good, what):
    global done
    done += 1
    if not good:
        failures.append(what)


def program(body, more=''):
    return f'Circuit Talk\n{{\n{body}\n}}\n{more}'


def wrong(source, part):
    errors = pulse.check_program(source)[0]['errors']
    check(len(errors) == 1 and part in errors[0]['message'], f'wanted "{part}", came {errors}')


FIRE = 'At(WakeUp) { Fire(talk); }'
OTHER = 'Circuit Other { At(Always) { Scale(Shared(1), 0.5f); } Keep({ "a" }); }'
write = lambda source: pulse.write_circuits(pulse.compile_program(source))
check(write(program('Memory talk = Remember(16);\n' + FIRE)) == 'pulse 1\ncircuit Talk\nremember 16\nend\n', 'the recipe')
check('remember 32\n' in write(program('At(WakeUp) { Fire(Remember()); }')), 'without the number')
wrong(program('Memory talk = Remember(2);\n' + FIRE), 'from 4 to 256 places')
wrong(program('Memory talk = Remember();\nFire(talk);'), 'only works inside At(WakeUp)')
wrong(program('Memory talk = Remember();\n' + FIRE + FIRE), 'already fires a memory')
wrong(program('Memory talk = Remember();\n' + FIRE + '\nAt(Always) { Scale(Shared(1), 0.5f); }'), 'has nothing else')
wrong(program('Memory talk = Remember();\n' + FIRE + '\nKeep({ "a" });'), 'has nothing else')
wrong(program('Memory talk = Remember();\n' + FIRE + '\nAt(FirstWord) { Skip(0); }'), 'has nothing else')
wrong(program('Memory talk = Remember();\nAt(WakeUp) { Fire(talk); Scale(Shared(1), 0.5f); }'), 'cannot be inside At(WakeUp)')
wrong(program('Memory talk = Remember();\n' + FIRE, OTHER), 'only circuit of its program')
wrong(program('Memory talk = Remember();'), 'changes nothing')
wrong(program('Memory talk = Remember();\nAt(WakeUp, Last(2)) { Fire(talk); }'), 'takes no time')
wrong('void Main() { Fire(Remember()); }', 'only works inside a Circuit')


class Engine:
    def __init__(self, gguf):
        self.p = subprocess.Popen([BUILD / 'dq_chat', gguf, '2000', '--any-shape'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, OMP_NUM_THREADS='1', CACHE_GB='0'))
        self.line()

    def line(self):
        return json.loads(self.p.stdout.readline())

    def order(self, text):
        self.p.stdin.write(text + (' model=any' if text.startswith('pulse ') else '') + '\n')  # These circuits do not say their model.
        self.p.stdin.flush()
        return self.line()

    def ask(self, ids):
        event, made = self.order(f"ask 12 -1 {' '.join(map(str, ids))}"), []
        while event['event'] not in ('end', 'error'):
            made += event.get('ids', [])
            event = self.line()
        return made if event['event'] == 'end' else event


def one(model):
    gguf = sorted(TINY.glob(f'{model}*.gguf'))[0]
    keys = read_keys(gguf)
    kind = keys['general.architecture']
    layers, hidden = keys[f'{kind}.block_count'] - keys.get(f'{kind}.nextn_predict_layers', 0), keys[f'{kind}.embedding_length']
    ids = [int(x) for x in (TINY / f'{model}.tokens.txt').read_text().split()]
    said = lambda what, good, seen='': check(good, f'{model}: {what} {seen}')
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        words, cases = FakeWords(layers, hidden), make_directions(folder, layers, hidden)
        for name, body in (('stays', 'Reinforce(0, a, 3.0f);\nRemove(1, b, 2.0f);'), ('rules', 'At(FirstWord, ToTheEnd) { Scale(Shared(0), -2.0f); }')):
            (folder / f'{name}.circuit').write_text(compiled(body, words=words, cases=cases).replace('circuit A', f'circuit {name}'))
        recipe = folder / 'talk.circuit'
        recipe.write_text(write(program('Memory talk = Remember(16);\n' + FIRE)))

        def probes(engine):
            engine.order('probes clear')
            for a in range(6):
                told = engine.order(f"probe fit {a % 4} 2 5 {' '.join(str(ids[(100 + a * 31 + k * 2) % len(ids)]) for k in range(12))}")
                said('probe', told['event'] == 'probe', told)

        chat, talk = Engine(gguf), ids[:40]
        weights = chat.order('weights')
        chat.ask(talk)
        probes(chat)
        made = chat.order(f"kindle {folder / 'a.fire'} symbol=1 recipe={recipe}")
        if made['event'] == 'error':
            raise RuntimeError(made['error'])
        said('made by the recipe', made.get('slots') == 16 and '\ncircuit Talk\n' in (folder / 'a.fire').read_text()[:200], made)
        plain = chat.order('state')

        # With circuits in, that the conversation has not read: the same memory, and they are still in.
        chat.order(f"pulse {folder / 'stays'}.circuit")
        chat.order(f"pulse {folder / 'rules'}.circuit")
        inside = chat.order('circuits')
        again = chat.order(f"kindle {folder / 'b.fire'} symbol=1 recipe={recipe}")
        said('the same memory with circuits in', again.get('left') == made.get('left') and (folder / 'a.fire').read_bytes() == (folder / 'b.fire').read_bytes(), again)
        said('they stay', chat.order('circuits') == inside and len(inside['circuits']) == 2 and chat.order('state') == plain, inside)

        # Fired with them in, or before them: the same place, and the same answer.
        fired = chat.order(f"fire {folder / 'a.fire'}")
        said('fired', fired.get('weights_same') is True and fired.get('left') == made.get('left'), fired)
        said('still in after it', chat.order('circuits') == inside)
        question = chat.order('held')['ids'] + ids[20:32]
        got = chat.ask(question)
        fresh = Engine(gguf)
        fresh.order(f"fire {folder / 'a.fire'}")
        alone = fresh.ask(question)
        fresh.order(f"fire {folder / 'a.fire'}")
        fresh.order(f"pulse {folder / 'stays'}.circuit")
        fresh.order(f"pulse {folder / 'rules'}.circuit")
        said('the order does not matter', got == fresh.ask(question) and len(got) == 12, got)
        moved = got != alone

        # Emptied, they are still in; out, everything is as in the file.
        chat.order('eject')
        said('eject leaves them', chat.order('circuits') == inside and chat.order('state')['position'] == 0)
        chat.order('unpulse')
        said('the weights came back', chat.order('weights') == weights)
        for file in (recipe, folder / 'a.fire'):
            told = chat.order(f'pulse {file}')
            said('a memory does not stay in', told['event'] == 'error' and 'fires once' in told['error'], told)
        chat.ask(talk)
        told = chat.order(f"kindle {folder / 'c.fire'} recipe={folder / 'stays'}.circuit")
        said('not a recipe', told['event'] == 'error' and 'no memory to make' in told['error'], told)
        for engine in (chat, fresh):
            engine.p.stdin.close()
            engine.p.wait(10)
    return moved


moved = sum(map(one, ('fused3', 'split_ties', 'allq8', 'no_ple')))
if not moved:
    failures.append('the circuits that stay changed no answer after a memory')
for x in failures[:12]:
    print('FAIL', x[:500])
print(f'{done - len(failures)} of {done} passed, the circuits changed the answer after the memory in {moved} of 4')
sys.exit(bool(failures))
