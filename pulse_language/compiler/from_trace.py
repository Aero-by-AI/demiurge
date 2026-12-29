"""Writes a Pulse program from what was measured: the trace of an answer (the lines of dq_knock) becomes a circuit over the pieces
that hold it. It adds nothing of its own: the pieces, their order and the numbers in the comments are those of the trace."""
import json
import re

WORDS = {'linear_head': 'Head', 'attention_head': 'Head', 'expert': 'Expert', 'shared': 'Shared'}
CREDITS = {'direct': 'direct', 'path': 'path'}                          # list of dq_knock -> field of its piece lines


class TraceError(Exception):
    pass


def read_trace(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.startswith('{')]


def make_name(text):
    """d-fact1 -> DFact1"""
    name = ''.join(w[:1].upper() + w[1:] for w in re.split(r'[^A-Za-z0-9]+', text) if w)
    return name if name[:1].isalpha() else 'Trace' + name


def _write_piece(kind, layer, index):
    return f'{WORDS[kind]}({layer})' if kind == 'shared' else f'{WORDS[kind]}({layer}, {index})'


def pick_pieces(events, ranking='direct', take=8):
    """the pieces of the last word that push the answer the most, as dq_knock picks them"""
    pool = [e for e in events if e['event'] == 'piece' and e['kind'] in WORDS]
    pool.sort(key=lambda e: -e[CREDITS[ranking]])                       # stable, like the engine
    return [e for e in pool[:take] if e[CREDITS[ranking]] > 0]


def assemble(events, name, ranking='direct', take=8, strength=0.0, draws=5):
    """trace -> source of a .pulse program"""
    start = next((e for e in events if e['event'] in ('start', 'barred')), None)
    if start is None:
        raise TraceError('this file is not a trace of dq_knock')
    if start['event'] == 'barred':
        raise TraceError(f"the trace was barred: the first two words are only {start['margin']:.2f} apart")
    chosen = pick_pieces(events, ranking, take)
    if not chosen:
        raise TraceError('no piece pushed towards this answer')
    pieces = [(_write_piece(e['kind'], e['layer'], e['index']) + ',', e) for e in chosen]
    width = max(len(text) for text, _ in pieces)
    listed = next((e['pieces'] for e in events if e['event'] == 'list' and e['list'] == ranking), [])
    knock = next((e for e in events if e['event'] == 'knock' and e['list'] == ranking and e['test'] == 'together'), None)
    head = [f"// Assembled from the trace {name}: {start['words']} words read, seed {start['seed']}.",
            f"// Word {start['a']} won over word {start['b']} by {start['margin']:.2f}."]
    same = [tuple(p[:3]) for p in listed] == [(e['kind'], e['layer'], e['index']) for e in chosen]
    if knock and same and strength == 0:                                # only what was measured with exactly these pieces
        head.append(f"// Measured: with these pieces off the distance goes to {knock['margin']:.2f}.")
    body = [f'\t\t{text:<{width}} // pushes {e[CREDITS[ranking]]:+.2f}, size {e["size"]:.2f}' for text, e in pieces]
    return '\n'.join(head + [f'Circuit {make_name(name)}', '{', '\tGroup key =', '\t{'] + body + ['\t};', '',
                             '\tAt(LastWord)', '\t{', f'\t\tScale(key, {_write_float(strength)});', '\t}',
                             f'\tProve(key, Random({draws}));', '}', ''])


def _write_float(x):
    text = f'{x:.9g}'
    if 'e' in text or 'n' in text:
        raise TraceError(f'strength {x} cannot be written in Pulse')
    return (text if '.' in text else text + '.0') + 'f'
