"""Where the concepts of a program come from: one direction for each layer, measured in the live-weights.
    NAME.npz   a traced region (field `dir`, [layers][hidden])
    NAME.npy   a case of the Pulso, [layers][hidden]
Directions of another model are refused by their size. Read here without numpy: the compiler needs nothing installed."""
import ast
import io
import math
import struct
import zipfile
from pathlib import Path


class DirectionError(ValueError):
    pass


def read_array(raw):
    """a .npy of 32 bit numbers -> (shape, bytes)"""
    f = io.BytesIO(raw)
    if f.read(6) != b'\x93NUMPY':
        raise DirectionError('it is not a .npy file')
    size = '<H' if f.read(2)[0] == 1 else '<I'
    head = ast.literal_eval(f.read(struct.unpack(size, f.read(struct.calcsize(size)))[0]).decode('latin-1'))
    body = f.read()
    if head['descr'] != '<f4' or head['fortran_order'] or len(body) != 4 * math.prod(head['shape']):
        raise DirectionError(f"directions have to be 32 bit numbers, row by row, and these are {head['descr']} {head['shape']}")
    return tuple(head['shape']), body


class Directions:
    def __init__(self, folder, layers, hidden):
        self.folder, self.shape = Path(folder), (layers, hidden)
        self.names = sorted({f.stem for f in self.folder.glob('*.np[yz]')})
        self.read = {}

    def get(self, name, layer):
        if name not in self.read:
            traced = self.folder / f'{name}.npz'
            if traced.exists():
                with zipfile.ZipFile(traced) as z:
                    if 'dir.npy' not in z.namelist():
                        raise DirectionError(f'"{name}" has no direction inside')
                    shape, body = read_array(z.read('dir.npy'))
            else:
                shape, body = read_array((self.folder / f'{name}.npy').read_bytes())
            if shape != self.shape:
                raise DirectionError(f'"{name}" was measured in another model: {shape[0]} layers of {shape[-1]}, this one has {self.shape[0]} of {self.shape[1]}')
            self.read[name] = body
        hidden = self.shape[1]
        return struct.unpack_from(f'<{hidden}f', self.read[name], layer * hidden * 4)

    def mix(self, concept, layer):
        """the unit direction of a concept, {name: weight}; the same sum of the Linguagem tab"""
        total = [0.0] * self.shape[1]
        for name, weight in concept.items():
            d = self.get(name, layer)
            size = math.sqrt(math.fsum(v * v for v in d)) + 1e-30
            total = [t + weight * v / size for t, v in zip(total, d)]
        size = math.sqrt(math.fsum(v * v for v in total))
        if not size > 1e-6:                                             # also what is not a number
            raise DirectionError(f"the concept {' + '.join(concept)} has no direction in layer {layer}")
        return [t / size for t in total]


def write_bits(values):
    return struct.pack(f'>{len(values)}f', *values).hex()
