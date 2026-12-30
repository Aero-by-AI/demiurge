"""The weights that a Pulse program leaves in the engine against the count of the live-weights panel (`_ops_conta` of tabs.py), number by
number: program -> compiled file -> engine -> matrices.
    test_weights.py run BUILD_FOLDER TINY_FOLDER     where the engine is; only the standard library
    test_weights.py judge FOLDER                     needs tabs.py of live-weights three folders up, which is not in this repository; where numpy is, over the folder that `run` left in BUILD_FOLDER/weights"""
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
        (folder / 'mix.circuit').write_text(pulse_front.write_circuits(plan, None, directions))
        subprocess.run([build / 'test_live', gguf, tiny / f'{model}.tokens.txt', 'decode', folder / 'mix.circuit', folder / 'out.bin'], check=True, stdin=subprocess.DEVNULL, timeout=30)
        # The same circuit in the program that a person runs: in, and out again.
        r = subprocess.run([build / 'pulse_run', gguf, tiny / f'{model}.tokens.txt', folder / 'mix.circuit', '--seed', '1'], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        answers = [e for e in map(json.loads, r.stdout.splitlines()) if e['event'] == 'answer']
        if r.returncode or [(e['when'], e['matrices']) for e in answers] != [('before', 0), ('in', 6), ('out', 0)] or answers[0]['words'] != answers[2]['words']:
            sys.exit(f'FAIL pulse_run {model}: {r.returncode} {answers} {r.stderr[-300:]}')
        changed += answers[0]['words'] != answers[1]['words']
    if not changed:
        sys.exit('FAIL no answer changed with the circuit in')
    print(len(MODELS), 'models written, to judge;', changed, 'gave another answer with the circuit in')


def judge(root):
    import numpy as np
    space = {'np': np}
    exec(re.search(r'^def _ops_conta\(.*?(?=^def )', (HERE.parents[1] / 'tabs.py').read_text(encoding='utf-8'), re.S | re.M)[0], space)
    passed = failed = 0
    for model in MODELS:
        folder = root / model
        a, b = np.load(folder / 'a.npz')['dir'].astype(float), np.load(folder / 'b.npy').astype(float)
        unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
        ops = {1: [(unit(a[1]), 1.0)], 2: [(unit(a[2]), 1.0), (unit(unit(a[2]) - .5 * unit(b[2])), -.7)], 3: [(unit(a[3]), 1.0), (unit(b[3]), 2.0)]}
        data, at, seen = (folder / 'out.bin').read_bytes(), 0, []
        while at < len(data):
            layer, matrix, rows, cols = map(int, np.frombuffer(data, '<u4', 4, at))
            size = rows * cols
            before, after = (np.frombuffer(data, '<f4', size, at + 16 + k * size * 4).reshape(rows, cols) for k in (0, 1))
            at += 16 + 2 * size * 4
            wanted = space['_ops_conta'](before.astype(np.float64), [{'r': r, 'forca': f} for r, f in ops[layer]])
            if layer == 1:  # The panel has no route: this is the count of the page.
                wanted = wanted + .8 * np.outer(unit(a[1]), unit(b[1]) @ wanted)
            gap = np.abs(after - wanted).max() / np.abs(before).max()
            good = gap < 2e-6 and np.abs(after - before).max() > 1e-3 * np.abs(before).max()
            passed, failed = passed + good, failed + (not good)
            seen.append((layer, matrix))
            if not good:
                print('FAIL', model, layer, matrix, gap)
        if sorted({x for x, _ in seen}) != [1, 2, 3] or len(set(seen)) != 6 or len(seen) != 6:
            failed += 1
            print('FAIL', model, 'matrices', seen)
    print(f'{passed} of {passed + failed} passed')
    return int(failed > 0 or passed != 24)


if sys.argv[1] == 'run':
    run(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
else:
    sys.exit(judge(Path(sys.argv[2])))
