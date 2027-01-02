"""What a circuit decides while the model answers: four more things in the language, over pulse_front.

    Concept wall = Region("impossible");

    Circuit Creative
    {
        Signal stuck = Along(21, wall);

        When(stuck > 0.35f, Last(8), Fade(4))              // condition and time
        {
            Scale(Expert(30, 7), 0.0f);
            Scale(Head(33, 2), 1.0f - 2.0f * stuck);       // route: layer 21 is read, layer 33 obeys
            Push(24, wall, -0.3f);
        }
        At(FirstWord, Last(20)) { Skip(31); }              // time without a condition; the experts of a layer are not calculated
        When(stuck > 0.6f, Once) { EndThinking(); }        // stop
    }

Importing this file puts the words in pulse_front; a program without them compiles to the same bytes as before."""
import math
import struct
from collections import namedtuple

import pulse_front as pulse
from directions import write_bits

base, Node = pulse.base, pulse.Node
MAX_WORDS = 100000
MAX_PUSH = 3                                                            # the one of Remove and Route; chosen, not measured
THINK, THOUGHT = '<think>', '</think>'
RULE_WORDS = ('Push', 'Skip', 'EndThinking', 'EndAnswer')               # only in a rule
STEADY_WORDS = ('Prove', 'Between', 'Keep', 'Remove', 'Reinforce', 'Route')      # never in a rule
TIMES = ('Wait', 'Last', 'Fade', 'Once', 'ToTheEnd')

Line = namedtuple('Line', 'base gain signal')                           # base + gain * signal; signal: (layer, ((region, weight), ...))
Limit = namedtuple('Limit', 'signal above value')

base.TYPES += ('Signal', 'Limit')
base.RESERVED |= {'Signal', 'Limit', 'When', 'FirstWord'}
base.BUILT_IN.update({
    'Along': ('Signal', [('Layer', 'layer'), ('Concept', 'concept')], 2),
    'Push': ('void', [('Layer', 'layer'), ('Concept', 'concept'), ('float', 'strength')], 3),
    'Skip': ('void', [('Layer', 'layer')], 1),
    'EndThinking': ('void', [], 0),
    'EndAnswer': ('void', [], 0),
})
pulse.CIRCUIT_WORDS += RULE_WORDS


def _single(value):
    """as the engine keeps it, in 32 bits"""
    return struct.unpack('<f', struct.pack('<f', value))[0]


def _write_signal(s):
    return f'Along({s[0]}, {base._write_concept(dict(s[1]))})'


@pulse._extend('_result_type')
def _sum_type(old, op, a, b):
    if a == b == 'Limit':
        return 'Limit' if op == '&&' else None
    if 'Signal' in (a, b) and all(x == 'Signal' or x in base.NUMBERS for x in (a, b)) and a != b:
        if op in ('+', '-', '*') or op == '/' and a == 'Signal':
            return 'Signal'
        return 'Limit' if op in ('<', '>') else None
    return old(op, a, b)


@pulse._extend('_operation_hint')
def _sum_hint(old, op, a, b):
    if a == b == 'Limit':
        return 'write one When for each side' if op == '||' else ''
    if a == b == 'Signal':
        return 'a rule looks at one signal at a time: compare each one with a number and join them with &&'
    if 'Signal' in (a, b) and op in ('<=', '>=', '==', '!='):
        return 'a signal is compared with < or >'
    if {a, b} in ({'Limit', 'Condition'}, {'Limit', 'bool'}):
        return 'a comparison with a Signal is decided in each word, so it only joins others of the same kind'
    return old(op, a, b)


@pulse._extend('_write')
def _write_value(old, v, t):
    if t == 'Signal':
        return f'{v.base:g} + {v.gain:g} * {_write_signal(v.signal)}'
    if t == 'Limit':
        return ' && '.join(f"{_write_signal(x.signal)} {'>' if x.above else '<'} {x.value:g}" for x in v)
    return old(v, t)


class Reader(pulse.Reader):
    def read_statement(self):
        p = self.current
        if self.accept('When'):
            self.expect('(')
            cond = self.read_expression()
        elif self.sees('At') and self.peek().value == '(' and self.peek(2).value == 'FirstWord':
            self.advance(), self.advance(), self.advance()
            cond = None
        else:
            return super().read_statement()
        times = {}
        while self.accept(','):
            self.read_time(times)
        self.close_condition()
        return Node('rule', p, cond=cond, times=times, body=self.read_body())

    def read_time(self, times):
        p = self.current
        if p.kind != 'name' or p.value not in TIMES:
            self.fail(f'expected a time but found {self.show()}', 'Wait(2), Last(8), Fade(4), Once or ToTheEnd')
        self.advance()
        if p.value in times:
            self.fail(f'{p.value} is twice here', where=p)
        value = None
        if p.value not in ('Once', 'ToTheEnd'):
            self.expect('(')
            value = self.read_expression()
            self.expect(')')
        times[p.value] = p, value


class Checker(pulse.Checker):
    def c_rule(self, node):
        if node.cond is not None:
            t = self.get_type(node.cond)
            if t not in (None, 'Limit'):
                self.error(node.cond, f'When expected a comparison with a Signal but found {t}', 'compare it, like stuck > 0.3f' if t == 'Signal' else 'write Signal stuck = Along(21, concept); and When(stuck > 0.3f)')
        for name, (_, value) in node.times.items():
            if value is not None:
                self.fit(value, 'int', name)
        self.inside(node.body)

    @staticmethod
    def condition_hint(t):
        return 'it is decided in each word of the answer: write When(...) { ... }' if t == 'Limit' else pulse.Checker.condition_hint(t)

    def t_sign(self, node):
        before = len(self.errors)
        t = self.get_type(node.a)
        if node.op == '-' and t == 'Signal':
            return t
        if node.op == '!' and t == 'Limit':
            self.error(node, "'!' does not work on a comparison with a Signal", 'turn it around: < in the place of >')
            return None
        del self.errors[before:]                                        # the base looks at it again
        return super().t_sign(node)

    def fit(self, node, wanted, where, braces=False):
        """the strength of Scale and of Push may follow a signal"""
        if wanted == 'float' and node.kind != 'braces' and where in ("'strength' of Scale", "'strength' of Push"):
            before = len(self.errors)
            if self.get_type(node) == 'Signal':
                return
            del self.errors[before:]
        super().fit(node, wanted, where, braces)


class Runner(pulse.Runner):
    def __init__(self, program, context):
        super().__init__(program, context)
        self.rule, self.rules = None, []

    def run_circuit(self, node):
        self.rules = []
        nothing = False
        try:
            super().run_circuit(node)
        except pulse.SourceError as e:
            nothing = bool(self.rules) and 'changes nothing' in e.message  # pulse_front does not know the rules
            if not nothing:
                raise
        if nothing:
            c, self.circuit = self.circuit, None
            for proof in c['proofs']:
                self.refuse_proof(proof['node'])
            self.plan['circuits'].append({'name': node.name, 'line': node.line, 'between': c['between'], 'layers': [], 'always': [], 'keep': [k[:2] for k in c['keep']], 'proofs': []})
        proved = {p for proof in self.plan['circuits'][-1]['proofs'] for p, _ in proof['actions']}
        always = {p for p, _ in self.plan['circuits'][-1]['always']}
        for rule in self.rules:
            for p, (_, where) in rule['scales'].items():
                if p in proved:
                    self.fail(where, f'{pulse._write_piece(p)} is also changed At(LastWord), and its proof would not count this rule', 'use one of the two')
                if p in always:
                    self.fail(where, f'{pulse._write_piece(p)} is also changed At(Always), and the two strengths would multiply', 'use one of the two')
        if self.rules:
            self.ask_keep(node, self.plan['circuits'][-1]['keep'])
        self.plan['circuits'][-1]['rules'] = self.rules

    def refuse_proof(self, node):
        self.fail(node, 'a proof is only of what changes At(LastWord)', 'use Keep to see what else a rule changes')

    def f_Prove(self, node, pieces, draws, questions=(), target=None):
        for rule in self.rules:
            if any(p in rule['scales'] for p in pieces):
                self.refuse_proof(node)
        super().f_Prove(node, pieces, draws, questions, target)

    def v_call(self, node):
        if self.rule and node.name in STEADY_WORDS:
            self.fail(node, f"{node.name} goes outside {self.rule['word']}")
        if self.circuit and not self.rule and node.name in RULE_WORDS:
            self.fail(node, f'{node.name} only works inside When or At(FirstWord)', f'write At(FirstWord) {{ {node.name}(...); }}')
        return super().v_call(node)

    # ---- the moment
    def c_moment(self, node):
        if self.rule:
            self.fail(node, f"At cannot be inside {self.rule['word']}")
        return super().c_moment(node)

    def c_rule(self, node):
        word = 'At(FirstWord)' if node.cond is None else 'When'
        if not self.circuit:
            self.fail(node, f'{word} only works inside a Circuit', 'write Circuit Name { ... }')
        if self.moment or self.rule:
            self.fail(node, f'{word} cannot be inside another moment', 'join the conditions with &&' if self.rule and node.cond is not None else '')
        rule = dict(self.read_times(node), word=word, line=node.line, when=self.join_limits(node, self.evaluate(node.cond)) if node.cond is not None else (), scales={}, pushes=[], skips=[], stop=None)
        self.rule = rule
        self.inside(node.body)
        self.rule = None
        if not (rule['scales'] or rule['pushes'] or rule['skips'] or rule['stop']):
            self.fail(node, f'this {word} changes nothing', 'write Scale, Push, Skip, EndThinking or EndAnswer inside it')
        self.rules.append(rule)
        self.warn_late(node, rule)

    def warn_late(self, node, rule):
        """a rule is decided after the last layer it reads; that one and the ones before it are already done in this word"""
        read = max([x.signal[0] for x in rule['when']] + [x.signal[0] for x in _lines_of(rule) if x.signal], default=-1)
        late = sorted({layer for layer in [p.layer for p in rule['scales']] + [p[0] for p in rule['pushes']] + rule['skips'] if layer <= read})
        if rule['once'] and late:
            self.warn(node, f"this rule is decided after layer {read}, so {'layer' if len(late) == 1 else 'layers'} {', '.join(map(str, late))} only {'changes' if len(late) == 1 else 'change'} in the next word")

    def read_times(self, node):
        times, got = node.times, {}
        for name, (where, value) in times.items():
            if value is None:
                continue
            got[name] = n = self.evaluate(value)
            least = 0 if name == 'Wait' else 1
            if not least <= n <= MAX_WORDS:
                self.fail(where, f'{name} takes from {least} to {MAX_WORDS} words, not {n}')
        for name in ('Last', 'Fade'):
            if name in times and 'ToTheEnd' in times:
                self.fail(times['ToTheEnd'][0], f'ToTheEnd and {name} do not go together')
        if 'Once' in times and node.cond is None:
            self.fail(times['Once'][0], 'At(FirstWord) already happens only once')
        end = 'ToTheEnd' in times or node.cond is None and not got.keys() & {'Last', 'Fade'}
        return {'wait': got.get('Wait', 0), 'last': 0 if end else got.get('Last', 1), 'fade': got.get('Fade', 0), 'once': 'Once' in times}

    def join_limits(self, node, limits):
        """a signal goes from -1 to 1: refuses what never happens and what always does"""
        for signal in dict.fromkeys(x.signal for x in limits):
            low = max([x.value for x in limits if x.signal == signal and x.above], default=-math.inf)
            high = min([x.value for x in limits if x.signal == signal and not x.above], default=math.inf)
            if low >= 1 or high <= -1 or low >= high:
                self.fail(node.cond, 'this never happens', f'{_write_signal(signal)} goes from -1 to 1')
            if low < -1 and high > 1:
                self.fail(node.cond, 'this always happens', 'At(FirstWord) { ... } is from the first word to the end')
        return limits

    # ---- signals and what is done with them
    def in_range(self, node, layer):
        if not 0 <= layer < self.layer_count:
            self.fail(node.args[0], f'layer {layer} does not exist', f'Layer goes from 0 to {self.layer_count - 1}')

    def direction(self, node, concept):
        if not concept:
            self.fail(node.args[1], 'this concept is empty: everything in it cancelled out')
        return tuple(concept.items())

    def f_Along(self, node, layer, concept):
        self.in_range(node, layer)
        return Line(0.0, 1.0, (layer, self.direction(node, concept)))

    def v_sign(self, node):
        if node.t != 'Signal':
            return super().v_sign(node)
        a = self.evaluate(node.a)
        return Line(-a.base, -a.gain, a.signal)

    def v_calc(self, node):
        if node.t not in ('Signal', 'Limit'):
            return super().v_calc(node)
        a, b, op = self.evaluate(node.a), self.evaluate(node.b), node.op
        if op == '&&':
            return a + b
        if op in ('<', '>'):
            line, number, above = (a, b, op == '>') if node.a.t == 'Signal' else (b, a, op == '<')
            if line.gain == 0:
                self.fail(node, 'nothing is left of the signal here')
            return Limit(line.signal, above == (line.gain > 0), self.keep_single(node, (number - line.base) / line.gain)),
        if op == '/':
            if b == 0:
                self.fail(node, 'division by zero')
            made = Line(a.base / b, a.gain / b, a.signal)
        elif op == '*':
            line, number = (a, b) if node.a.t == 'Signal' else (b, a)
            made = Line(line.base * number, line.gain * number, line.signal)
        elif node.a.t == 'Signal':
            made = a._replace(base=a.base + b if op == '+' else a.base - b)
        else:
            made = b._replace(base=a + b.base) if op == '+' else Line(a - b.base, -b.gain, b.signal)
        self.refuse_too_big(node, float(made.base)), self.refuse_too_big(node, float(made.gain))
        return made

    def keep_single(self, node, value):
        try:
            return _single(value)
        except OverflowError:
            self.fail(node, 'this number is too big')

    def read_strength(self, node, strength):
        line = strength if isinstance(strength, Line) else Line(strength, 0.0, None)
        gain = self.keep_single(node, line.gain)
        return Line(self.keep_single(node, line.base), gain, line.signal if gain else None)

    def f_Scale(self, node, pieces, strength):
        if not self.rule:
            if isinstance(strength, Line):
                self.fail(node.args[1], 'a strength that follows a Signal needs When or At(FirstWord)', 'write At(FirstWord) { Scale(...); }')
            return super().f_Scale(node, pieces, strength)
        if not pieces:
            self.fail(node.args[0], 'this Group is empty')
        line = self.read_strength(node.args[1], strength)
        if line.base == 1 and not line.gain:
            self.fail(node.args[1], 'strength 1 leaves the pieces as they are', '0 turns them off, 2 doubles them')
        for p in pieces:
            if p in self.rule['scales']:
                self.fail(node, f"{pulse._write_piece(p)} was already changed on line {self.rule['scales'][p][1].line}")
            self.in_range(node, p.layer)
            self.rule['scales'][p] = line, node

    def f_Push(self, node, layer, concept, strength):
        self.in_range(node, layer)
        line = self.read_strength(node.args[2], strength)
        if not line.base and not line.gain:
            self.fail(node.args[2], 'strength 0 pushes nothing')
        if abs(line.base) + abs(line.gain) > MAX_PUSH:                  # a signal goes from -1 to 1
            self.fail(node.args[2], f'this push reaches strength {abs(line.base) + abs(line.gain):g}, out of range', f'it goes up to {MAX_PUSH}; 1 is as large as what enters the experts of the layer')
        self.rule['pushes'].append((layer, self.direction(node, concept), line))

    def f_Skip(self, node, layer):
        self.in_range(node, layer)
        if layer in self.rule['skips']:
            self.fail(node, f'layer {layer} is already skipped here')
        self.rule['skips'].append(layer)

    def end(self, node, what):
        if self.rule['stop']:
            self.fail(node, f"this {self.rule['word']} already has a stop")
        self.rule['stop'] = what

    def f_EndThinking(self, node):
        self.end(node, 'thinking')

    def f_EndAnswer(self, node):
        self.end(node, 'answer')


base._Reader, base._Checker, base._Runner = Reader, Checker, Runner


def _lines_of(rule):
    """every Line of a rule, to know its signals"""
    return [x for x, _ in rule['scales'].values()] + [x for *_, x in rule['pushes']]


def write_rules(rules, words=None, directions=None):
    """the lines of the rules of one circuit, as Signals.h reads them"""
    def bits(layer, concept, line):
        try:
            return write_bits(directions.mix(dict(concept), layer))
        except ValueError as e:
            raise pulse.SourceError(line, 1, str(e))

    def gain(x):
        return f'{x.base:.9g}' + (f' {x.gain:.9g} {signals[x.signal]}' if x.signal else '')

    signals, lines = {}, []
    for rule in rules:
        for s in [x.signal for x in rule['when']] + [x.signal for x in _lines_of(rule) if x.signal]:
            if s not in signals:
                signals[s] = len(signals)
                lines.append(f"signal {s[0]} {bits(s[0], s[1], rule['line'])}")
    for rule in rules:
        lines.append(f"rule {rule['wait']} {rule['last']} {rule['fade']} {'once' if rule['once'] else 'again'}")
        lines += [f"when {signals[x.signal]} {'above' if x.above else 'below'} {x.value:.9g}" for x in rule['when']]
        lines += [f"scale {p.kind} {p.layer}{'' if p.kind == 'shared' else f' {p.index}'} {gain(x)}" for p, (x, _) in rule['scales'].items()]
        lines += [f"push {layer} {bits(layer, concept, rule['line'])} {gain(x)}" for layer, concept, x in rule['pushes']]
        lines += [f'skip {layer}' for layer in rule['skips']]
        if rule['stop'] == 'thinking':
            opens, closes = (words.tokenizer.ids[w] for w in (THINK, THOUGHT))
            lines.append(' '.join(map(str, ['end_of thinking', opens, closes, *words.cut('\n\n')])))
        elif rule['stop']:
            lines.append(f'end_of answer {words.stop}')
    return lines


def _over(name):
    def put(new):
        old = getattr(pulse, name)
        setattr(pulse, name, lambda *a, **k: new(old, *a, **k))
        return getattr(pulse, name)
    return put


def _rules(plan):
    return [r for c in plan['circuits'] for r in c.get('rules', ())]


@_over('needs_words')
def needs_words(old, plan):
    return old(plan) or any(r['stop'] for r in _rules(plan))


@_over('needs_directions')
def needs_directions(old, plan):
    return old(plan) or any(r['when'] or r['pushes'] or any(x.signal for x in _lines_of(r)) for r in _rules(plan))


@_over('write_circuits')
def write_circuits(old, plan, words=None, directions=None):
    out = 'pulse 1\n'
    for c in plan['circuits']:
        text = old({**plan, 'circuits': [c]}, words, directions).removeprefix('pulse 1\n')
        rules = write_rules(c.get('rules', ()), words, directions)
        out += text.removesuffix('end\n') + ''.join(line + '\n' for line in rules) + 'end\n' if rules else text
    return out


compile_program, check_program, SourceError = pulse.compile_program, pulse.check_program, pulse.SourceError
