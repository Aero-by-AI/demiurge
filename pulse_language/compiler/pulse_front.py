"""Pulse: the language of the Linguagem tab plus circuits. Reads a .pulse program and gives the plan, or the compiled .circuit file.

    Circuit Fact1
    {
        Group key = { Expert(38, 125), Shared(36) };

        At(LastWord) { Scale(key, 0.0f); }
        Prove(key, Random(5));
    }

In a circuit, Remove, Reinforce and Route distort the weights while it is in, and At(Always) changes the pieces in every word.

The reader, the types and the execution are those of the live section `ling_frente` of tabs.py: it is loaded from there and extended
here, never copied. A circuit runs at compile time, like Main; what is left of it is a list of pieces with their strength, each one
under a proof. A piece changed without a proof does not compile."""
import difflib
import itertools
import math
import re
import struct
import sys
import types
from collections import namedtuple
from pathlib import Path

from directions import write_bits

TABS = Path(__file__).resolve().parents[3] / 'tabs.py'
WEIGHT_WORDS = ('Answer', 'Protect', 'Expect', 'ExpectFewer', 'ExpectMore')
CIRCUIT_WORDS = ('Route', 'Scale', 'Prove', 'Between', 'Keep')
MIN_DRAWS, MAX_DRAWS = 5, 1000
MIN_QUESTIONS, MAX_KEPT_WORDS = 4, 200


def _load_base():
    """the live section of tabs.py as a module of its own; tabs.py itself (the panel) is not imported"""
    text = TABS.read_text(encoding='utf-8')
    start = text.index('# ===== ling_frente')
    end = text.index('\n# ===== ', start + 1)
    module = types.ModuleType('pulse_base')
    module.__dict__.update(difflib=difflib, itertools=itertools, math=math, re=re, sys=sys, namedtuple=namedtuple)
    exec(compile('\n' * text.count('\n', 0, start) + text[start:end], str(TABS), 'exec'), module.__dict__)
    return module


base = _load_base()
SourceError, Node = base.ErroFonte, base.No
Piece = namedtuple('Piece', 'kind layer index')

base.TIPOS += ('Piece', 'Group')
base.RESERVADAS |= {'Piece', 'Group', 'Circuit', 'At', 'LastWord', 'Always'}
base.EMBUTIDAS.update({
    'Head': ('Piece', [('Layer', 'layer'), ('int', 'index')], 2),
    'Expert': ('Piece', [('Layer', 'layer'), ('int', 'index')], 2),
    'Shared': ('Piece', [('Layer', 'layer')], 1),
    'Scale': ('void', [('Group', 'pieces'), ('float', 'strength')], 2),
    'Route': ('void', [('Layer', 'layer'), ('Concept', 'from'), ('Concept', 'to'), ('float', 'strength')], 3),
    'Random': ('Control', [('int', 'draws')], 1),
    'Prove': ('void', [('Group', 'pieces'), ('Control', 'against'), ('Samples', 'questions')], 2),
    'Between': ('void', [('Text', 'word'), ('Text', 'other')], 2),
    'Keep': ('void', [('Samples', 'questions'), ('int', 'words')], 1),
})


def _write_piece(p):
    return f'Shared({p.layer})' if p.kind == 'shared' else f'{p.kind.capitalize()}({p.layer}, {p.index})'


def _extend(name):
    """replaces a function of the base; the new one receives the old one first"""
    def put(new):
        old = getattr(base, name)
        setattr(base, name, lambda *a: new(old, *a))
        return new
    return put


@_extend('_tipo_conta')
def _sum_type(old, op, a, b):
    if op == '+' and a in ('Group', 'Piece') and b in ('Group', 'Piece'):
        return 'Group'
    return old(op, a, b)


@_extend('_dica_troca')
def _swap_hint(old, found, wanted):
    if wanted == 'Control':
        return 'write Random(5)'
    if wanted == 'Group':
        return 'write { Expert(3, 7), Head(4, 1) }'
    return old(found, wanted)


@_extend('_escreve')
def _write_value(old, v, t):
    if t == 'Piece':
        return _write_piece(v)
    if t == 'Group':
        return '{ ' + ', '.join(map(_write_piece, v)) + ' }'
    return f'Random({v})' if t == 'Control' else old(v, t)


class Reader(base._Leitor):
    def programa(self):
        prog = super().programa()
        prog['circuitos'] = [n for n in prog['globais'] if n.tipo == 'circuito']
        prog['globais'] = [n for n in prog['globais'] if n.tipo != 'circuito']
        return prog

    def topo(self):
        if not self.aceita('Circuit'):
            return super().topo()
        name = self.le_nome('circuit')
        return Node('circuito', name, nome=name.valor, corpo=self.bloco())

    def comando(self):
        if self.ve('Circuit'):
            self.falha('a Circuit goes outside the functions and the other circuits')
        p = self.aceita('At')
        if not p:
            return super().comando()
        self.espera('(')
        moment = 'always' if self.aceita('Always') else 'last_word' if self.aceita('LastWord') else None
        if not moment:
            self.falha(f'At expected LastWord, FirstWord or Always but found {self.mostra()}', 'LastWord: only the last word of the text; FirstWord: from the first word of the answer; Always: every word while the circuit is in; WakeUp: once, when a memory fires')
        self.espera(')')
        return Node('quando', p, momento=moment, corpo=self.corpo())


class Checker(base._Conferencia):
    def tudo(self):
        super().tudo()
        seen = {}
        for c in self.prog['circuitos']:
            if c.nome in base.EMBUTIDAS or c.nome in self.funcoes or c.nome in self.escopos[0]:
                self.erro(c, f"'{c.nome}' already has another use", 'pick another name')
            elif c.nome in seen:
                self.erro(c, f"there is already a circuit '{c.nome}' on line {seen[c.nome]}", 'pick another name')
            seen.setdefault(c.nome, c.linha)
            self.retorno = 'void'
            self.dentro(c.corpo)

    def confere_main(self):
        if self.prog['circuitos'] and not any(f.nome.lower() == 'main' for f in self.prog['funcoes']):
            return                                                      # a program of circuits needs no Main
        super().confere_main()

    def c_quando(self, no):
        self.dentro(no.corpo)

    def encaixa(self, no, quer, onde, chaves=False):
        """one Piece is accepted where a Group goes"""
        if quer != 'Group' or no.tipo == 'chaves':
            return super().encaixa(no, quer, onde, chaves)
        t = self.tipo(no)
        no.single = t == 'Piece'
        if t not in (None, 'Piece', 'Group'):
            self.erro(no, f'{onde} expected Group but found {t}', base._dica_troca(t, quer))

    def chaves(self, no, quer):
        if quer != 'Group':
            return super().chaves(no, quer)
        no.t = quer
        for x in no.itens:                                              # { } is an empty group, to be filled in a loop
            self.encaixa(x, 'Piece', quer)


class Runner(base._Execucao):
    def __init__(self, prog, contexto):
        super().__init__(prog, contexto)
        self.circuit, self.moment = None, None

    def roda(self):
        circuits = self.prog['circuitos']
        if not circuits or 'Main' in self.funcoes:
            super().roda()
        else:
            for g in self.prog['globais']:
                self.c_declara(g)
        if circuits:                                                    # a program without them keeps the plan it always had
            self.plano['circuitos'] = []
        for c in circuits:
            self.run_circuit(c)
        return self.plano

    def run_circuit(self, no):
        self.circuit = {'name': no.nome, 'line': no.linha, 'changes': {}, 'always': {}, 'layers': [], 'proofs': [], 'between': None, 'keep': []}
        self.escopos = [self.globais, {}]
        self.comandos(no.corpo)
        changes, under = self.circuit['changes'], {}
        if not changes and not self.circuit['always'] and not self.circuit['layers']:
            self.falha(no, f"the circuit '{no.nome}' changes nothing", 'write At(LastWord) { Scale(..., 0.0f); }')
        for proof in self.circuit['proofs']:
            for p in proof['pieces']:
                if p in self.circuit['always']:
                    self.falha(proof['no'], f'{_write_piece(p)} is changed At(Always) and a proof is only of the last word', 'use Keep to see what else it changes')
                if p not in changes:
                    self.falha(proof['no'], f'{_write_piece(p)} is proved here but the circuit does not change it')
                if p in under:
                    self.falha(proof['no'], f'{_write_piece(p)} already has a proof on line {under[p]}', 'one proof for each piece')
                under[p] = proof['no'].linha
        for p, (_, where) in changes.items():
            if p not in under:
                self.falha(where, f'{_write_piece(p)} is changed but never proved', 'add Prove(..., Random(5))')
        for proof in self.circuit['proofs'][1:]:
            if bool(proof['questions']) != bool(self.circuit['proofs'][0]['questions']):
                self.falha(proof['no'], 'either all the proofs of a circuit have questions or none has')
        for proof in self.circuit['proofs']:
            for q, _, where in self.circuit['keep']:
                if q in proof['questions']:
                    self.falha(where, f"'{q}' is also a question of the proof on line {proof['no'].linha}", 'keep the answers of other questions')
        self.plano['circuitos'].append({'name': no.nome, 'line': no.linha, 'between': self.circuit['between'], 'layers': self.circuit['layers'], 'always': [(p, s) for p, (s, _) in self.circuit['always'].items()], 'keep': [k[:2] for k in self.circuit['keep']], 'proofs': [
            {'name': f['name'], 'draws': f['draws'], 'questions': f['questions'], 'actions': [(p, changes[p][0]) for p in f['pieces']]} for f in self.circuit['proofs']]})
        self.circuit = None

    def c_quando(self, no):
        if not self.circuit:
            self.falha(no, 'At only works inside a Circuit')
        if self.moment:
            self.falha(no, 'this At is already inside another one')
        self.moment = no.momento
        r = self.dentro(no.corpo)
        self.moment = None
        return r

    def valor(self, no):
        v = super().valor(no)
        return (v,) if getattr(no, 'single', False) else v

    def v_chaves(self, no):
        v = super().v_chaves(no)
        return self.no_repeats(no, v) if no.t == 'Group' else v

    def v_conta(self, no):
        if no.t != 'Group':
            return super().v_conta(no)
        a, b = ((v,) if isinstance(v, Piece) else v for v in (self.valor(no.a), self.valor(no.b)))
        return self.no_repeats(no, a + b)

    def no_repeats(self, no, pieces):
        for i, p in enumerate(pieces):
            if p in pieces[:i]:
                self.falha(no, f'{_write_piece(p)} is twice in this Group')
        return pieces

    def v_chamada(self, no):
        if self.circuit and no.nome in WEIGHT_WORDS:
            self.falha(no, f"'{no.nome}' changes the weights, so it cannot be inside a Circuit", 'move it to Main')
        if not self.circuit and no.nome in CIRCUIT_WORDS:
            self.falha(no, f"'{no.nome}' only works inside a Circuit", 'write Circuit Name { ... }')
        return super().v_chamada(no)

    def regra_se(self, no, cond):
        if self.circuit:
            self.falha(no, 'a Condition cannot be inside a Circuit yet', 'use it in Main')
        return super().regra_se(no, cond)

    def piece(self, no, layer, index=0):
        if layer < 0 or index < 0:
            self.falha(no, f'{_write_piece(Piece(no.nome.lower(), layer, index))} does not exist', 'layers and pieces start at 0')
        return Piece(no.nome.lower(), layer, index)

    f_Head = f_Expert = f_Shared = piece

    def f_Random(self, no, draws):
        if not MIN_DRAWS <= draws <= MAX_DRAWS:
            self.falha(no, f'Random takes from {MIN_DRAWS} to {MAX_DRAWS} draws, not {draws}', 'more draws, less room for luck: 1 in draws + 1')
        return draws

    def f_Scale(self, no, pieces, strength):
        if not self.moment:
            self.falha(no, 'Scale needs a moment', 'write At(LastWord) { Scale(...); }')
        if not pieces:
            self.falha(no.args[0], 'this Group is empty')
        try:
            strength = struct.unpack('f', struct.pack('f', strength))[0]  # what the engine will use
        except OverflowError:
            self.falha(no.args[1], 'this strength is too big')
        if strength == 1:
            self.falha(no.args[1], 'strength 1 leaves the pieces as they are', '0 turns them off, 2 doubles them')
        for p in pieces:
            for changes in (self.circuit['changes'], self.circuit['always']):
                if p in changes:
                    self.falha(no, f"{_write_piece(p)} was already changed on line {changes[p][1].linha}")
            self.circuit['always' if self.moment == 'always' else 'changes'][p] = strength, no

    def camada(self, no, layer, concept, strength, side):
        """Remove and Reinforce: in Main they go to the plan of the Linguagem, in a circuit they are its own"""
        if not self.circuit:
            return super().camada(no, layer, concept, strength, side)
        if self.moment:
            self.falha(no, f'{no.nome} goes outside At', 'it changes the weights, in every word while the circuit is in')
        whole, self.plano['camadas'] = self.plano['camadas'], []
        try:
            super().camada(no, layer, concept, strength, side)          # the same rules and the same messages
            self.circuit['layers'] += self.plano['camadas']
        finally:
            self.plano['camadas'] = whole

    def f_Route(self, no, layer, start, to, strength=1.0):
        """what the layer writes along `start` also goes out along `to`"""
        if not to:
            self.falha(no.args[2], 'this concept is empty: everything in it cancelled out')
        if start == to:
            self.falha(no.args[2], 'a route needs two different concepts', 'to make one stronger, write Reinforce')
        if not 0 < strength <= 3:
            self.falha(no.args[3], f'strength {strength:g} is out of range', 'it goes from above 0 to 3; for the opposite side, route to -1.0f * the concept')
        self.camada(no, layer, start, strength, 1)
        self.circuit['layers'][-1]['to'] = dict(to)

    def f_Prove(self, no, pieces, draws, questions=()):
        if self.moment:
            self.falha(no, 'Prove goes outside At')
        if not pieces:
            self.falha(no.args[0], 'this Group is empty')
        if len(no.args) > 2:
            questions = self.different(no.args[2], questions)
            if len(questions) < MIN_QUESTIONS:
                self.falha(no.args[2], f'a proof over questions needs at least {MIN_QUESTIONS}, not {len(questions)}', 'with one text only, leave them out and give the text to pulse_run')
        name = no.args[0].nome if no.args[0].tipo == 'nome' else 'group'
        self.circuit['proofs'].append({'name': name, 'draws': draws, 'pieces': pieces, 'questions': questions, 'no': no})

    def f_Between(self, no, word, other):
        if self.moment:
            self.falha(no, 'Between goes outside At')
        if self.circuit['between']:
            self.falha(no, f"this circuit already has a Between on line {self.circuit['between'][2]}")
        if not word or not other or word == other:
            self.falha(no, 'Between takes two different words')
        self.circuit['between'] = word, other, no.linha

    def f_Keep(self, no, questions, words=24):
        if self.moment:
            self.falha(no, 'Keep goes outside At')
        if not 1 <= words <= MAX_KEPT_WORDS:
            self.falha(no.args[1], f'Keep compares from 1 to {MAX_KEPT_WORDS} words, not {words}')
        self.different(no.args[0], questions + tuple(k[0] for k in self.circuit['keep']))
        self.circuit['keep'] += [(q, words, no) for q in questions]

    def different(self, no, questions):
        for i, q in enumerate(questions):
            if q in questions[:i]:
                self.falha(no, f"'{q}' is twice in these questions")
        return tuple(questions)


base._Leitor, base._Conferencia, base._Execucao = Reader, Checker, Runner


def compile_program(source, context=None):
    """program -> plan; the one of the Linguagem, plus 'circuitos' if the program has any. Raises SourceError, the first error."""
    return base.compila(source, context)


def check_program(source, context=None):
    """for a screen: ({'ok', 'erros': [{'linha', 'coluna', 'msg', 'dica'}]}, plan or None)"""
    return base.confere(source, context)


def needs_words(plan):
    """does the compiled file depend on the vocabulary of a model?"""
    return any(c['between'] or c['keep'] or any(p['questions'] for p in c['proofs']) for c in plan['circuitos'])


def needs_directions(plan):
    return any(c['layers'] for c in plan['circuitos'])


def write_circuits(plan, words=None, directions=None):
    """the compiled file that Pulse.h reads. words: a words.Words, only for programs with questions, Between or Keep;
    directions: a directions.Directions, only for programs with Remove, Reinforce or Route"""
    lines = ['pulse 1']
    for c in plan['circuitos']:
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
        for o in c['layers']:
            try:
                sides = [directions.mix(x, o['camada']) for x in (o.get('to'), o['conceito']) if x]
            except ValueError as e:
                raise SourceError(o['linha'], 1, str(e))
            lines.append(f"{'route' if len(sides) > 1 else 'remove'} {o['camada']} all {struct.unpack('f', struct.pack('f', o['forca']))[0]:.9g} 1 {' '.join(map(write_bits, sides))}")
        for proof in c['proofs']:
            lines.append(f"prove {proof['name']} {proof['draws']}")
            for p, strength in proof['actions']:
                lines.append(f"last_word {p.kind} {p.layer}{'' if p.kind == 'shared' else f' {p.index}'} {strength:.9g}")
            lines += [' '.join(map(str, ['question', *words.ask(q)])) for q in proof['questions']]
        lines += [' '.join(map(str, ['keep', count, *words.ask(q)])) for q, count in c['keep']]
        lines.append('end')
    return '\n'.join(lines) + '\n'
