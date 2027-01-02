"""A circuit over the weights of the tiny models, in and out of the engine: program -> compiled file -> engine -> answers.
    test_weights.py run BUILD_FOLDER TINY_FOLDER"""
import json
import random
import re
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MODELS = ('fused3', 'split_ties', 'allq8', 'no_ple')
PROGRAM = '''
Concept a = Region("a");
Concept b = Region("b");
Circuit Mix
{
	for (Layer l = 1; l <= 3; l++)
	{
		Remove(l, a, 1.0f);
	}
	Reinforce(2, a - 0.5f * b, 0.7f);
	Remove(3, b, 2.0f);
	Route(1, b, a, 0.8f);
	Keep({ "added" });
}
'''


def write_array(shape, draw):
    head = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape}, }}"
    head += ' ' * (63 - (10 + len(head)) % 64) + '\n'
    count = shape[0] * shape[1]
    return b'\x93NUMPY\x01\x00' + struct.pack('<H', len(head)) + head.encode() + struct.pack(f'<{count}f', *(draw.gauss(0, 7) for _ in range(count)))


def run(build, tiny):
    sys.path.insert(0, str(HERE / 'compiler'))
    import pulse_front
    import words  # noqa: F401  it says where the tokenizer is
    sys.path.insert(0, str(HERE / 'tests' / 'signals'))
    from test_signals import FakeWords
    from directions import Directions
    from tokenizer import read_keys
    changed = 0
    for model in MODELS:
        gguf = sorted(tiny.glob(f'{model}*.gguf'))[0]
        keys = read_keys(gguf)
        kind = keys['general.architecture']
        shape = keys[f'{kind}.block_count'], keys[f'{kind}.embedding_length']
        folder, draw = build / 'weights' / model, random.Random(5)
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(folder / 'a.npz', 'w') as z:
            z.writestr('dir.npy', write_array(shape, draw))
        (folder / 'b.npy').write_bytes(write_array(shape, draw))
        directions = Directions(folder, *shape)
        plan = pulse_front.compile_program(PROGRAM, dict(layers=shape[0], regions=directions.names))
        text = pulse_front.write_circuits(plan, FakeWords(*shape), directions)
        (folder / 'mix.circuit').write_text(re.sub(r'^(keep|stop) .*\n', '', text, flags=re.M))  # Only the weights are looked at here.
        subprocess.run([build / 'test_live', gguf, tiny / f'{model}.tokens.txt', 'decode', folder / 'mix.circuit', folder / 'out.bin'], check=True, stdin=subprocess.DEVNULL, timeout=30)
        # The same circuit in the program that a person runs: in, and out again.
        r = subprocess.run([build / 'pulse_run', gguf, tiny / f'{model}.tokens.txt', folder / 'mix.circuit', '--seed', '1'], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        answers = [e for e in map(json.loads, r.stdout.splitlines()) if e['event'] == 'answer']
        if r.returncode or [(e['when'], e['matrices']) for e in answers] != [('before', 0), ('in', 6), ('out', 0)] or answers[0]['words'] != answers[2]['words']:
            sys.exit(f'FAIL pulse_run {model}: {r.returncode} {answers} {r.stderr[-300:]}')
        changed += answers[0]['words'] != answers[1]['words']
    if not changed:
        sys.exit('FAIL no answer changed with the circuit in')
    print(len(MODELS), 'models written;', changed, 'gave another answer with the circuit in')


if sys.argv[1] == 'run':
    run(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
