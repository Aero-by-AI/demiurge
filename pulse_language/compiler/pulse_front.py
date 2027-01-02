"""Pulse: the language of pulse_base plus circuits. Reads a .pulse program and gives the plan, or the compiled .circuit file.

    Circuit Fact1
    {
        Group key = { Expert(38, 125), Shared(36) };

        At(LastWord) { Scale(key, 0.0f); }
        Prove(key, Random(5));
    }

In a circuit, Remove, Reinforce and Route distort the weights while it is in, and At(Always) changes the pieces in every word.

The parser and type checker live in pulse_base. Pulse extends them with circuits. A piece changed without a proof does not compile, and
neither does a circuit that stays (weights, At(Always), rules) without a Keep."""
import math
import struct
from collections import namedtuple

import pulse_base as base
from directions import write_bits

WEIGHT_WORDS = ('Answer', 'Protect', 'Expect', 'ExpectFewer', 'ExpectMore')
CIRCUIT_WORDS = ('Route', 'Scale', 'Prove', 'Between', 'Keep')
MIN_DRAWS, MAX_DRAWS = 5, 1000
MIN_QUESTIONS, MAX_KEPT_WORDS = 4, 200
MAX_DUAL = 10                                                           # chosen, not measured: two directions over 0.995 alike are refused


SourceError, Node = base.SourceError, base.Node
Piece = namedtuple('Piece', 'kind layer index')

base.TYPES += ('Piece', 'Group')
base.RESERVED |= {'Piece', 'Group', 'Circuit', 'At', 'LastWord', 'Always'}
base.BUILT_IN.update({
    'Head': ('Piece', [('Layer', 'layer'), ('int', 'index')], 2),
    'Expert': ('Piece', [('Layer', 'layer'), ('int', 'index')], 2),
    'Shared': ('Piece', [('Layer', 'layer')], 1),
    'Scale': ('void', [('Group', 'pieces'), ('float', 'strength')], 2),
    'Route': ('void', [('Layer', 'layer'), ('Concept', 'from'), ('Concept', 'to'), ('float', 'strength')], 3),
    'Random': ('Control', [('int', 'draws'), ('int', 'attempts')], 1),
    'Prove': ('void', [('Group', 'pieces'), ('Control', 'against'), ('Samples', 'questions'), ('Text', 'target')], 2),
    'Between': ('void', [('Text', 'word'), ('Text', 'other')], 2),
    'Keep': ('void', [('Samples', 'questions'), ('int', 'words')], 1),
})


def _write_piece(p):
    return f'Shared({p.layer})' if p.kind == 'shared' else f'{p.kind.capitalize()}({p.layer}, {p.index})'


def _same_line(a, b):
    """do two concepts, {name: weight}, always give the same direction, or one and its opposite?"""
    if a.keys() != b.keys() or not a:
        return False
    name = max(a, key=lambda n: abs(a[n]))
    return all(math.isclose(a[n] * b[name], b[n] * a[name], rel_tol=1e-9, abs_tol=1e-12) for n in a)


def _extend(name):
    """replaces a function of the base; the new one receives the old one first"""
    def put(new):
        old = getattr(base, name)
        setattr(base, name, lambda *a: new(old, *a))
        return new
    return put


@_extend('_result_type')
def _sum_type(old, op, a, b):
    if op == '+' and a in ('Group', 'Piece') and b in ('Group', 'Piece'):
        return 'Group'
    return old(op, a, b)


@_extend('_type_hint')
def _swap_hint(old, found, wanted):
    if wanted == 'Control':
        return 'write Random(5)'
    if wanted == 'Group':
        return 'write { Expert(3, 7), Head(4, 1) }'
    return old(found, wanted)


@_extend('_write')
def _write_value(old, v, t):
    if t == 'Piece':
        return _write_piece(v)
    if t == 'Group':
        return '{ ' + ', '.join(map(_write_piece, v)) + ' }'
    return f'Random({v})' if t == 'Control' else old(v, t)


class Reader(base._Reader):
    def read_program(self):
        program = super().read_program()
        program['circuits'] = [n for n in program['globals'] if n.kind == 'circuit']
        program['globals'] = [n for n in program['globals'] if n.kind != 'circuit']
        return program

    def read_top(self):
        if not self.accept('Circuit'):
            return super().read_top()
        name = self.read_name('circuit')
        return Node('circuit', name, name=name.value, body=self.read_block())

    def read_statement(self):
        if self.sees('Circuit'):
            self.fail('a Circuit goes outside the functions and the other circuits')
        p = self.accept('At')
        if not p:
            return super().read_statement()
        self.expect('(')
        moment = 'always' if self.accept('Always') else 'last_word' if self.accept('LastWord') else None
        if not moment:
            self.fail(f'At expected LastWord, FirstWord or Always but found {self.show()}', 'LastWord: only the last word of the text; FirstWord: from the first word of the answer; Always: every word while the circuit is in; WakeUp: once, when a memory fires')
        self.expect(')')
        return Node('moment', p, moment=moment, body=self.read_body())


class Checker(base._Checker):
    def check_all(self):
        super().check_all()
        seen = {}
        for c in self.program['circuits']:
            if c.name in base.BUILT_IN or c.name in self.functions or c.name in self.scopes[0]:
                self.error(c, f"'{c.name}' already has another use", 'pick another name')
            elif c.name in seen:
                self.error(c, f"there is already a circuit '{c.name}' on line {seen[c.name]}", 'pick another name')
            seen.setdefault(c.name, c.line)
            self.returns = 'void'
            self.inside(c.body)

    def check_main(self):
        if self.program['circuits'] and not any(f.name.lower() == 'main' for f in self.program['functions']):
            return                                                      # a program of circuits needs no Main
        super().check_main()

    def c_moment(self, node):
        self.inside(node.body)

    def fit(self, node, wanted, where, braces=False):
        """one Piece is accepted where a Group goes"""
        if where == "'questions' of Prove" and node.kind != 'braces':
            t = self.get_type(node)
            if t not in (None, 'Text', 'Samples'):
                self.note(node, f'{where} expected Samples or Text but found {t}')
            return
        if wanted != 'Group' or node.kind == 'braces':
            return super().fit(node, wanted, where, braces)
        t = self.get_type(node)
        node.single = t == 'Piece'
        if t not in (None, 'Piece', 'Group'):
            self.error(node, f'{where} expected Group but found {t}', base._type_hint(t, wanted))

    def check_braces(self, node, wanted):
        if wanted != 'Group':
            return super().check_braces(node, wanted)
        node.t = wanted
        for x in node.items:                                            # { } is an empty group, to be filled in a loop
            self.fit(x, 'Piece', wanted)


class Runner(base._Runner):
    def __init__(self, program, context):
        super().__init__(program, context)
        self.circuit, self.moment = None, None

    def run(self):
        circuits = self.program['circuits']
        if not circuits or 'Main' in self.functions:
            super().run()
        else:
            for g in self.program['globals']:
                self.c_declare(g)
        if circuits:                                                    # a program without them keeps the plan it always had
            self.plan['circuits'] = []
        for c in circuits:
            self.run_circuit(c)
        return self.plan

    def run_circuit(self, node):
        self.circuit = {'name': node.name, 'line': node.line, 'changes': {}, 'always': {}, 'layers': [], 'proofs': [], 'between': None, 'keep': []}
        self.scopes = [self.globals, {}]
        self.statements(node.body)
        changes, under = self.circuit['changes'], {}
        if not changes and not self.circuit['always'] and not self.circuit['layers']:
            self.fail(node, f"the circuit '{node.name}' changes nothing", 'write At(LastWord) { Scale(..., 0.0f); }')
        for proof in self.circuit['proofs']:
            for p in proof['pieces']:
                if p in self.circuit['always']:
                    self.fail(proof['node'], f'{_write_piece(p)} is changed At(Always) and a proof is only of the last word', 'use Keep to see what else it changes')
                if p not in changes:
                    self.fail(proof['node'], f'{_write_piece(p)} is proved here but the circuit does not change it')
                if p in under:
                    self.fail(proof['node'], f'{_write_piece(p)} already has a proof on line {under[p]}', 'one proof for each piece')
                under[p] = proof['node'].line
        for p, (_, where) in changes.items():
            if p not in under:
                self.fail(where, f'{_write_piece(p)} is changed but never proved', 'add Prove(..., Random(5))')
        for proof in self.circuit['proofs'][1:]:
            if bool(proof['questions']) != bool(self.circuit['proofs'][0]['questions']):
                self.fail(proof['node'], 'either all the proofs of a circuit have questions or none has')
        for proof in self.circuit['proofs']:
            for q, _, where in self.circuit['keep']:
                if q in proof['questions']:
                    self.fail(where, f"'{q}' is also a question of the proof on line {proof['node'].line}", 'keep the answers of other questions')
        if self.circuit['layers'] or self.circuit['always']:
            self.ask_keep(node, self.circuit['keep'])
        self.plan['circuits'].append({'name': node.name, 'line': node.line, 'between': self.circuit['between'], 'layers': self.circuit['layers'], 'always': [(p, s) for p, (s, _) in self.circuit['always'].items()], 'keep': [k[:2] for k in self.circuit['keep']], 'proofs': [
            {'name': f['name'], 'draws': f['draws'], 'questions': f['questions'], **({'target': f['target'], 'line': f['node'].line} if f['target'] is not None else {}), 'actions': [(p, changes[p][0]) for p in f['pieces']]} for f in self.circuit['proofs']]})
        self.circuit = None

    def ask_keep(self, node, keep):
        """what stays in every word has no draws to face, so at least the answers of other questions are compared"""
        if not keep:
            self.fail(node, f"the circuit '{node.name}' acts beyond the last word and has no Keep", 'write Keep({ "a question whose answer has to stay" }, 24);')

    def warn(self, node, text):
        self.plan.setdefault('warnings', []).append((node.line, text))

    def c_moment(self, node):
        if not self.circuit:
            self.fail(node, 'At only works inside a Circuit')
        if self.moment:
            self.fail(node, 'this At is already inside another one')
        self.moment = node.moment
        r = self.inside(node.body)
        self.moment = None
        return r

    def evaluate(self, node):
        v = super().evaluate(node)
        return (v,) if getattr(node, 'single', False) else v

    def v_braces(self, node):
        v = super().v_braces(node)
        return self.no_repeats(node, v) if node.t == 'Group' else v

    def v_calc(self, node):
        if node.t != 'Group':
            return super().v_calc(node)
        a, b = ((v,) if isinstance(v, Piece) else v for v in (self.evaluate(node.a), self.evaluate(node.b)))
        return self.no_repeats(node, a + b)

    def no_repeats(self, node, pieces):
        for i, p in enumerate(pieces):
            if p in pieces[:i]:
                self.fail(node, f'{_write_piece(p)} is twice in this Group')
        return pieces

    def v_call(self, node):
        if self.circuit and node.name in WEIGHT_WORDS:
            self.fail(node, f"'{node.name}' changes the weights, so it cannot be inside a Circuit", 'move it to Main')
        if not self.circuit and node.name in CIRCUIT_WORDS:
            self.fail(node, f"'{node.name}' only works inside a Circuit", 'write Circuit Name { ... }')
        return super().v_call(node)

    def make_rule(self, node, cond):
        if self.circuit:
            self.fail(node, 'a Condition cannot be inside a Circuit yet', 'use it in Main')
        return super().make_rule(node, cond)

    def piece(self, node, layer, index=0):
        if layer < 0 or index < 0:
            self.fail(node, f'{_write_piece(Piece(node.name.lower(), layer, index))} does not exist', 'layers and pieces start at 0')
        return Piece(node.name.lower(), layer, index)

    f_Head = f_Expert = f_Shared = piece

    def f_Random(self, node, draws, attempts=None):
        if not MIN_DRAWS <= draws <= MAX_DRAWS:
            self.fail(node, f'Random takes from {MIN_DRAWS} to {MAX_DRAWS} draws, not {draws}', 'more draws, less room for luck: 1 in draws + 1')
        if attempts is None:
            return draws  # preserve old circuit files, including Random(5)
        if not 1 <= attempts <= (MAX_DRAWS + 1) // 20:
            self.fail(node.args[1], f'Random takes from 1 to {(MAX_DRAWS + 1) // 20} attempts, not {attempts}')
        return max(draws, 20 * attempts - 1)

    def f_Scale(self, node, pieces, strength):
        if not self.moment:
            self.fail(node, 'Scale needs a moment', 'write At(LastWord) { Scale(...); }')
        if not pieces:
            self.fail(node.args[0], 'this Group is empty')
        try:
            strength = struct.unpack('<f', struct.pack('<f', strength))[0]  # what the engine will use
        except OverflowError:
            self.fail(node.args[1], 'this strength is too big')
        if strength == 1:
            self.fail(node.args[1], 'strength 1 leaves the pieces as they are', '0 turns them off, 2 doubles them')
        for p in pieces:
            for changes in (self.circuit['changes'], self.circuit['always']):
                if p in changes:
                    self.fail(node, f"{_write_piece(p)} was already changed on line {changes[p][1].line}")
            self.circuit['always' if self.moment == 'always' else 'changes'][p] = strength, node

    def distort(self, node, layer, concept, strength, side):
        """Remove and Reinforce: in Main they go to the plan of the program, in a circuit they are its own"""
        if not self.circuit:
            return super().distort(node, layer, concept, strength, side)
        if self.moment:
            self.fail(node, f'{node.name} goes outside At', 'it changes the weights, in every word while the circuit is in')
        if node.name != 'Route':
            for o in self.circuit['layers']:
                if o['layer'] == layer and not o.get('to') and _same_line(o['concept'], concept):
                    self.fail(node, f"layer {layer} already changes this concept on line {o['line']}", 'Remove and Reinforce take it once in each layer: put the two strengths in one')
        whole, self.plan['layers'] = self.plan['layers'], []
        try:
            super().distort(node, layer, concept, strength, side)       # the same rules and the same messages
            self.circuit['layers'] += self.plan['layers']
        finally:
            self.plan['layers'] = whole

    def f_Route(self, node, layer, start, to, strength=1.0):
        """what the layer writes along `start` also goes out along `to`"""
        if not to:
            self.fail(node.args[2], 'this concept is empty: everything in it cancelled out')
        if start == to:
            self.fail(node.args[2], 'a route needs two different concepts', 'to make one stronger, write Reinforce')
        if not 0 < strength <= 3:
            self.fail(node.args[3], f'strength {strength:g} is out of range', 'it goes from above 0 to 3; for the opposite side, route to -1.0f * the concept')
        here = [o for o in self.circuit['layers'] if o['layer'] == layer] if self.circuit else []
        for o in here[::-1]:
            if o.get('to'):
                if o['to'].keys() & start.keys():                       # this Route may have put something there again
                    break
                continue
            if o['strength'] == 1 and _same_line(o['concept'], start):
                self.fail(node, f"line {o['line']} already took this concept out of layer {layer}: nothing is left to carry", 'write the Route first and the Remove after it')
        self.distort(node, layer, start, strength, 1)
        self.circuit['layers'][-1]['to'] = dict(to)

    def f_Prove(self, node, pieces, draws, questions=(), target=None):
        if self.moment:
            self.fail(node, 'Prove goes outside At')
        if not pieces:
            self.fail(node.args[0], 'this Group is empty')
        if isinstance(questions, str):
            if target is not None:
                self.fail(node.args[2], 'give the questions as Samples before the target')
            target, questions = questions, ()
        elif len(node.args) > 2:
            questions = self.different(node.args[2], questions)
            if len(questions) < MIN_QUESTIONS:
                self.fail(node.args[2], f'a proof over questions needs at least {MIN_QUESTIONS}, not {len(questions)}', 'with one text only, leave them out and give the text to pulse_run')
        name = node.args[0].name if node.args[0].kind == 'name' else 'group'
        self.circuit['proofs'].append({'name': name, 'draws': draws, 'pieces': pieces, 'questions': questions, 'target': target, 'node': node})

    def f_Between(self, node, word, other):
        if self.moment:
            self.fail(node, 'Between goes outside At')
        if self.circuit['between']:
            self.fail(node, f"this circuit already has a Between on line {self.circuit['between'][2]}")
        if not word or not other or word == other:
            self.fail(node, 'Between takes two different words')
        self.circuit['between'] = word, other, node.line

    def f_Keep(self, node, questions, words=24):
        if self.moment:
            self.fail(node, 'Keep goes outside At')
        if not 1 <= words <= MAX_KEPT_WORDS:
            self.fail(node.args[1], f'Keep compares from 1 to {MAX_KEPT_WORDS} words, not {words}')
        self.different(node.args[0], questions + tuple(k[0] for k in self.circuit['keep']))
        self.circuit['keep'] += [(q, words, node) for q in questions]

    def different(self, node, questions):
        for i, q in enumerate(questions):
            if q in questions[:i]:
                self.fail(node, f"'{q}' is twice in these questions")
        return tuple(questions)


base._Reader, base._Checker, base._Runner = Reader, Checker, Runner


def compile_program(source, context=None):
    """program -> plan; the one of pulse_base, plus 'circuits' if the program has any. Raises SourceError, the first error."""
    return base.compile_source(source, context)


def check_program(source, context=None):
    """for a screen: ({'ok', 'errors': [{'line', 'column', 'message', 'hint'}]}, plan or None)"""
    return base.check_source(source, context)


def needs_words(plan):
    """does the compiled file depend on the vocabulary of a model?"""
    return any(c['between'] or c['keep'] or any(p['questions'] or 'target' in p for p in c['proofs']) for c in plan['circuits'])


def needs_directions(plan):
    return any(c['layers'] for c in plan['circuits'])


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _find_duals(sides):
    """for unit directions, the vectors that give 1 along their own and 0 along each of the others; None if they are almost made of each other"""
    n = len(sides)
    rows = [[_dot(a, b) for b in sides] + [float(i == j) for j in range(n)] for i, a in enumerate(sides)]
    for i in range(n):
        best = max(range(i, n), key=lambda r: abs(rows[r][i]))
        rows[i], rows[best] = rows[best], rows[i]
        if abs(rows[i][i]) < 1e-9:
            return None
        rows[i] = [v / rows[i][i] for v in rows[i]]
        rows = [r if k == i else [v - r[i] * p for v, p in zip(r, rows[i])] for k, r in enumerate(rows)]
    duals = [[_dot(r[n:], column) for column in zip(*sides)] for r in rows]
    return duals if all(math.hypot(*d) <= MAX_DUAL for d in duals) else None


def _write_layers(layers, directions):
    """the lines of Remove, Reinforce and Route. One after the other, two removals of a layer would spoil each other: the second gives back part
    of what the first took. So, when there are several, each one reads its direction and writes along its dual, which the others do not see:
    W = W - strength * dual (direction^T W). It is a `route` of the file, and any order gives the same."""
    made = []
    for o in layers:
        try:
            made.append([directions.mix(x, o['layer']) for x in (o.get('to'), o['concept']) if x])
        except ValueError as e:
            raise SourceError(o['line'], 1, str(e))
    strengths = [o['strength'] for o in layers]
    for layer in dict.fromkeys(o['layer'] for o in layers):
        at = [i for i, o in enumerate(layers) if o['layer'] == layer and not o.get('to')]
        if len(at) < 2:
            continue
        duals = _find_duals([made[i][0] for i in at])
        if not duals:
            raise SourceError(layers[at[-1]]['line'], 1, f'the directions that change in layer {layer} are almost the same one', f"leave out one of the lines {', '.join(str(layers[i]['line']) for i in at)}")
        for i, dual in zip(at, duals):
            size = math.hypot(*dual)
            made[i] = [[-math.copysign(1, strengths[i]) * v / size for v in dual], made[i][0]]
            strengths[i] = abs(strengths[i]) * size
    return [f"{'route' if len(sides) > 1 else 'remove'} {o['layer']} all {struct.unpack('<f', struct.pack('<f', strength))[0]:.9g} 1 {' '.join(map(write_bits, sides))}"
            for o, sides, strength in zip(layers, made, strengths)]


def write_circuits(plan, words=None, directions=None):
    """the compiled file that Pulse.h reads. words: a words.Words, only for programs with questions, Between or Keep;
    directions: a directions.Directions, only for programs with Remove, Reinforce or Route"""
    lines = ['pulse 1']
    for c in plan['circuits']:
        lines.append(f"circuit {c['name']}")
        if c['between']:
            *two, line = c['between']
            cut = [words.cut(w) for w in two]
            for w, numbers in zip(two, cut):
                if len(numbers) != 1:
                    raise SourceError(line, 1, f"this model writes '{w}' in {len(numbers)} parts and Between compares one", f"the first part is '{words.read(numbers[:1])}'")
            lines.append(f'between {cut[0][0]} {cut[1][0]}')
        if c['keep'] or (words and (c['always'] or c['layers'] or c.get('rules'))):
            lines.append(f'stop {words.stop}')
        for p, strength in c['always']:
            lines.append(f"always {p.kind} {p.layer}{'' if p.kind == 'shared' else f' {p.index}'} {strength:.9g}")
        lines += _write_layers(c['layers'], directions)
        for proof in c['proofs']:
            lines.append(f"prove {proof['name']} {proof['draws']}")
            if 'target' in proof:
                cut = words.cut(proof['target'])
                if len(cut) != 1:
                    raise SourceError(proof['line'], 1, f'Prove needs one target token, got {len(cut)}')
                lines.append(f'target {cut[0]}')
            for p, strength in proof['actions']:
                lines.append(f"last_word {p.kind} {p.layer}{'' if p.kind == 'shared' else f' {p.index}'} {strength:.9g}")
            lines += [' '.join(map(str, ['question', *words.ask(q)])) for q in proof['questions']]
        lines += [' '.join(map(str, ['keep', count, *words.ask(q)])) for q, count in c['keep']]
        lines.append('end')
    return '\n'.join(lines) + '\n'
