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
THINK, THOUGHT = '<think>', '</think>'
RULE_WORDS = ('Push', 'Skip', 'EndThinking', 'EndAnswer')               # only in a rule
STEADY_WORDS = ('Prove', 'Between', 'Keep', 'Remove', 'Reinforce', 'Route')      # never in a rule
TIMES = ('Wait', 'Last', 'Fade', 'Once', 'ToTheEnd')

Line = namedtuple('Line', 'base gain signal')                           # base + gain * signal; signal: (layer, ((region, weight), ...))
Limit = namedtuple('Limit', 'signal above value')

base.TIPOS += ('Signal', 'Limit')
base.RESERVADAS |= {'Signal', 'Limit', 'When', 'FirstWord'}
base.EMBUTIDAS.update({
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
    return f'Along({s[0]}, {base._escreve_conceito(dict(s[1]))})'


@pulse._extend('_tipo_conta')
def _sum_type(old, op, a, b):
    if a == b == 'Limit':
        return 'Limit' if op == '&&' else None
    if 'Signal' in (a, b) and all(x == 'Signal' or x in base.NUMEROS for x in (a, b)) and a != b:
        if op in ('+', '-', '*') or op == '/' and a == 'Signal':
            return 'Signal'
        return 'Limit' if op in ('<', '>') else None
    return old(op, a, b)


@pulse._extend('_dica_conta')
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


@pulse._extend('_escreve')
def _write_value(old, v, t):
    if t == 'Signal':
        return f'{v.base:g} + {v.gain:g} * {_write_signal(v.signal)}'
    if t == 'Limit':
        return ' && '.join(f"{_write_signal(x.signal)} {'>' if x.above else '<'} {x.value:g}" for x in v)
    return old(v, t)


class Reader(pulse.Reader):
    def comando(self):
        p = self.atual
        if self.aceita('When'):
            self.espera('(')
            cond = self.expressao()
        elif self.ve('At') and self.olha().valor == '(' and self.olha(2).valor == 'FirstWord':
            self.anda(), self.anda(), self.anda()
            cond = None
        else:
            return super().comando()
        times = {}
        while self.aceita(','):
            self.read_time(times)
        self.fecha_condicao()
        return Node('regra', p, cond=cond, times=times, corpo=self.corpo())

    def read_time(self, times):
        p = self.atual
        if p.tipo != 'nome' or p.valor not in TIMES:
            self.falha(f'expected a time but found {self.mostra()}', 'Wait(2), Last(8), Fade(4), Once or ToTheEnd')
        self.anda()
        if p.valor in times:
            self.falha(f'{p.valor} is twice here', onde=p)
        value = None
        if p.valor not in ('Once', 'ToTheEnd'):
            self.espera('(')
            value = self.expressao()
            self.espera(')')
        times[p.valor] = p, value


class Checker(pulse.Checker):
    def c_regra(self, no):
        if no.cond is not None:
            t = self.tipo(no.cond)
            if t not in (None, 'Limit'):
                self.erro(no.cond, f'When expected a comparison with a Signal but found {t}', 'compare it, like stuck > 0.3f' if t == 'Signal' else 'write Signal stuck = Along(21, concept); and When(stuck > 0.3f)')
        for name, (_, value) in no.times.items():
            if value is not None:
                self.encaixa(value, 'int', name)
        self.dentro(no.corpo)

    @staticmethod
    def dica_condicao(t):
        return 'it is decided in each word of the answer: write When(...) { ... }' if t == 'Limit' else pulse.Checker.dica_condicao(t)

    def t_sinal(self, no):
        before = len(self.erros)
        t = self.tipo(no.a)
        if no.op == '-' and t == 'Signal':
            return t
        if no.op == '!' and t == 'Limit':
            self.erro(no, "'!' does not work on a comparison with a Signal", 'turn it around: < in the place of >')
            return None
        del self.erros[before:]                                         # the base looks at it again
        return super().t_sinal(no)

    def encaixa(self, no, quer, onde, chaves=False):
        """the strength of Scale and of Push may follow a signal"""
        if quer == 'float' and no.tipo != 'chaves' and onde in ("'strength' of Scale", "'strength' of Push"):
            before = len(self.erros)
            if self.tipo(no) == 'Signal':
                return
            del self.erros[before:]
        super().encaixa(no, quer, onde, chaves)


class Runner(pulse.Runner):
    def __init__(self, prog, contexto):
        super().__init__(prog, contexto)
        self.rule, self.rules = None, []

    def run_circuit(self, no):
        self.rules = []
        nothing = False
        try:
            super().run_circuit(no)
        except pulse.SourceError as e:
            nothing = bool(self.rules) and 'changes nothing' in e.msg    # pulse_front does not know the rules
            if not nothing:
                raise
        if nothing:
            c, self.circuit = self.circuit, None
            for proof in c['proofs']:
                self.refuse_proof(proof['no'])
            self.plano['circuitos'].append({'name': no.nome, 'line': no.linha, 'between': c['between'], 'layers': [], 'always': [], 'keep': [k[:2] for k in c['keep']], 'proofs': []})
        proved = {p for proof in self.plano['circuitos'][-1]['proofs'] for p, _ in proof['actions']}
        for rule in self.rules:
            for p, (_, where) in rule['scales'].items():
                if p in proved:
                    self.falha(where, f'{pulse._write_piece(p)} is also changed At(LastWord), and its proof would not count this rule', 'use one of the two')
        self.plano['circuitos'][-1]['rules'] = self.rules

    def refuse_proof(self, no):
        self.falha(no, 'a proof is only of what changes At(LastWord)', 'use Keep to see what else a rule changes')

    def f_Prove(self, no, pieces, draws, questions=()):
        for rule in self.rules:
            if any(p in rule['scales'] for p in pieces):
                self.refuse_proof(no)
        super().f_Prove(no, pieces, draws, questions)

    def v_chamada(self, no):
        if self.rule and no.nome in STEADY_WORDS:
            self.falha(no, f"{no.nome} goes outside {self.rule['word']}")
        if self.circuit and not self.rule and no.nome in RULE_WORDS:
            self.falha(no, f'{no.nome} only works inside When or At(FirstWord)', f'write At(FirstWord) {{ {no.nome}(...); }}')
        return super().v_chamada(no)

    # ---- the moment
    def c_quando(self, no):
        if self.rule:
            self.falha(no, f"At cannot be inside {self.rule['word']}")
        return super().c_quando(no)

    def c_regra(self, no):
        word = 'At(FirstWord)' if no.cond is None else 'When'
        if not self.circuit:
            self.falha(no, f'{word} only works inside a Circuit', 'write Circuit Name { ... }')
        if self.moment or self.rule:
            self.falha(no, f'{word} cannot be inside another moment', 'join the conditions with &&' if self.rule and no.cond is not None else '')
        rule = dict(self.read_times(no), word=word, line=no.linha, when=self.join_limits(no, self.valor(no.cond)) if no.cond is not None else (), scales={}, pushes=[], skips=[], stop=None)
        self.rule = rule
        self.dentro(no.corpo)
        self.rule = None
        if not (rule['scales'] or rule['pushes'] or rule['skips'] or rule['stop']):
            self.falha(no, f'this {word} changes nothing', 'write Scale, Push, Skip, EndThinking or EndAnswer inside it')
        self.rules.append(rule)

    def read_times(self, no):
        times, got = no.times, {}
        for name, (where, value) in times.items():
            if value is None:
                continue
            got[name] = n = self.valor(value)
            least = 0 if name == 'Wait' else 1
            if not least <= n <= MAX_WORDS:
                self.falha(where, f'{name} takes from {least} to {MAX_WORDS} words, not {n}')
        for name in ('Last', 'Fade'):
            if name in times and 'ToTheEnd' in times:
                self.falha(times['ToTheEnd'][0], f'ToTheEnd and {name} do not go together')
        if 'Once' in times and no.cond is None:
            self.falha(times['Once'][0], 'At(FirstWord) already happens only once')
        end = 'ToTheEnd' in times or no.cond is None and not got.keys() & {'Last', 'Fade'}
        return {'wait': got.get('Wait', 0), 'last': 0 if end else got.get('Last', 1), 'fade': got.get('Fade', 0), 'once': 'Once' in times}

    def join_limits(self, no, limits):
        """a signal goes from -1 to 1: refuses what never happens and what always does"""
        for signal in dict.fromkeys(x.signal for x in limits):
            low = max([x.value for x in limits if x.signal == signal and x.above], default=-math.inf)
            high = min([x.value for x in limits if x.signal == signal and not x.above], default=math.inf)
            if low >= 1 or high <= -1 or low >= high:
                self.falha(no.cond, 'this never happens', f'{_write_signal(signal)} goes from -1 to 1')
            if low < -1 and high > 1:
                self.falha(no.cond, 'this always happens', 'At(FirstWord) { ... } is from the first word to the end')
        return limits

    # ---- signals and what is done with them
    def in_range(self, no, layer):
        if not 0 <= layer < self.n_camadas:
            self.falha(no.args[0], f'layer {layer} does not exist', f'Layer goes from 0 to {self.n_camadas - 1}')

    def direction(self, no, concept):
        if not concept:
            self.falha(no.args[1], 'this concept is empty: everything in it cancelled out')
        return tuple(concept.items())

    def f_Along(self, no, layer, concept):
        self.in_range(no, layer)
        return Line(0.0, 1.0, (layer, self.direction(no, concept)))

    def v_sinal(self, no):
        if no.t != 'Signal':
            return super().v_sinal(no)
        a = self.valor(no.a)
        return Line(-a.base, -a.gain, a.signal)

    def v_conta(self, no):
        if no.t not in ('Signal', 'Limit'):
            return super().v_conta(no)
        a, b, op = self.valor(no.a), self.valor(no.b), no.op
        if op == '&&':
            return a + b
        if op in ('<', '>'):
            line, number, above = (a, b, op == '>') if no.a.t == 'Signal' else (b, a, op == '<')
            if line.gain == 0:
                self.falha(no, 'nothing is left of the signal here')
            return Limit(line.signal, above == (line.gain > 0), self.keep_single(no, (number - line.base) / line.gain)),
        if op == '/':
            if b == 0:
                self.falha(no, 'division by zero')
            made = Line(a.base / b, a.gain / b, a.signal)
        elif op == '*':
            line, number = (a, b) if no.a.t == 'Signal' else (b, a)
            made = Line(line.base * number, line.gain * number, line.signal)
        elif no.a.t == 'Signal':
            made = a._replace(base=a.base + b if op == '+' else a.base - b)
        else:
            made = b._replace(base=a + b.base) if op == '+' else Line(a - b.base, -b.gain, b.signal)
        self.cabe(no, float(made.base)), self.cabe(no, float(made.gain))
        return made

    def keep_single(self, no, value):
        try:
            return _single(value)
        except OverflowError:
            self.falha(no, 'this number is too big')

    def read_strength(self, no, strength):
        line = strength if isinstance(strength, Line) else Line(strength, 0.0, None)
        gain = self.keep_single(no, line.gain)
        return Line(self.keep_single(no, line.base), gain, line.signal if gain else None)

    def f_Scale(self, no, pieces, strength):
        if not self.rule:
            if isinstance(strength, Line):
                self.falha(no.args[1], 'a strength that follows a Signal needs When or At(FirstWord)', 'write At(FirstWord) { Scale(...); }')
            return super().f_Scale(no, pieces, strength)
        if not pieces:
            self.falha(no.args[0], 'this Group is empty')
        line = self.read_strength(no.args[1], strength)
        if line.base == 1 and not line.gain:
            self.falha(no.args[1], 'strength 1 leaves the pieces as they are', '0 turns them off, 2 doubles them')
        for p in pieces:
            if p in self.rule['scales']:
                self.falha(no, f"{pulse._write_piece(p)} was already changed on line {self.rule['scales'][p][1].linha}")
            self.in_range(no, p.layer)
            self.rule['scales'][p] = line, no

    def f_Push(self, no, layer, concept, strength):
        self.in_range(no, layer)
        line = self.read_strength(no.args[2], strength)
        if not line.base and not line.gain:
            self.falha(no.args[2], 'strength 0 pushes nothing')
        self.rule['pushes'].append((layer, self.direction(no, concept), line))

    def f_Skip(self, no, layer):
        self.in_range(no, layer)
        if layer in self.rule['skips']:
            self.falha(no, f'layer {layer} is already skipped here')
        self.rule['skips'].append(layer)

    def end(self, no, what):
        if self.rule['stop']:
            self.falha(no, f"this {self.rule['word']} already has a stop")
        self.rule['stop'] = what

    def f_EndThinking(self, no):
        self.end(no, 'thinking')

    def f_EndAnswer(self, no):
        self.end(no, 'answer')


base._Leitor, base._Conferencia, base._Execucao = Reader, Checker, Runner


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
    return [r for c in plan['circuitos'] for r in c.get('rules', ())]


@_over('needs_words')
def needs_words(old, plan):
    return old(plan) or any(r['stop'] for r in _rules(plan))


@_over('needs_directions')
def needs_directions(old, plan):
    return old(plan) or any(r['when'] or r['pushes'] or any(x.signal for x in _lines_of(r)) for r in _rules(plan))


@_over('write_circuits')
def write_circuits(old, plan, words=None, directions=None):
    out = 'pulse 1\n'
    for c in plan['circuitos']:
        text = old({**plan, 'circuitos': [c]}, words, directions).removeprefix('pulse 1\n')
        rules = write_rules(c.get('rules', ()), words, directions)
        out += text.removesuffix('end\n') + ''.join(line + '\n' for line in rules) + 'end\n' if rules else text
    return out


compile_program, check_program, SourceError = pulse.compile_program, pulse.check_program, pulse.SourceError
