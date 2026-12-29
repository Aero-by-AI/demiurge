"""The circuit of a memory: what the conversation leaves in the weights, fired once when she wakes. Over signals.py.

    Circuit Talk
    {
        Memory talk = Remember(32);
        At(WakeUp) { Fire(talk); }
    }

Its weights depend on a conversation that does not exist yet, so the compiled file only says how to make them (`remember 32`). The engine
finds them at the sleep (`kindle FILE recipe=TALK.circuit`) and gives the finished circuit, which `fire` puts in, runs once and takes out.
Importing this file puts the words in pulse_front; a program without them compiles to the same bytes as before."""
import pulse_front as pulse
import signals

base, Node = pulse.base, pulse.Node
MIN_SLOTS, MAX_SLOTS, SLOTS = 4, 256, 32
WAKE = 'wake_up'
OWN = ('Fire', 'Print')

base.TIPOS += ('Memory',)
base.RESERVADAS |= {'Memory', 'WakeUp'}
base.EMBUTIDAS.update({
    'Remember': ('Memory', [('int', 'slots')], 0),
    'Fire': ('void', [('Memory', 'memory')], 1),
})
pulse.CIRCUIT_WORDS += ('Fire',)


@pulse._extend('_dica_troca')
def _swap_hint(old, found, wanted):
    return 'write Remember(32)' if wanted == 'Memory' else old(found, wanted)


@pulse._extend('_escreve')
def _write_value(old, v, t):
    return f'Remember({v})' if t == 'Memory' else old(v, t)


class Reader(base._Leitor):
    def comando(self):
        p = self.atual
        if not (self.ve('At') and self.olha().valor == '(' and self.olha(2).valor == 'WakeUp'):
            return super().comando()
        self.anda(), self.anda(), self.anda()
        if self.ve(','):
            self.falha('At(WakeUp) takes no time', 'the circuit fires once and goes out')
        self.espera(')')
        return Node('quando', p, momento=WAKE, corpo=self.corpo())


class Runner(base._Execucao):
    def __init__(self, prog, contexto):
        super().__init__(prog, contexto)
        self.fired = None

    def roda(self):
        plan = super().roda()
        circuits = plan.get('circuitos', ())
        for c in circuits:
            if c.get('memory') and len(circuits) > 1:
                raise pulse.SourceError(c['line'], 1, f"'{c['name']}' is a memory and has to be the only circuit of its program", 'the others go in and out by themselves, from another file')
        return plan

    def run_circuit(self, no):
        self.fired = None
        try:
            super().run_circuit(no)
        except pulse.SourceError as e:
            if not self.fired or 'changes nothing' not in e.msg:
                raise
            c, self.circuit = self.circuit, None
            if not (c['proofs'] or c['keep'] or c['between']):
                self.plano['circuitos'].append({'name': no.nome, 'line': no.linha, 'between': None, 'layers': [], 'always': [], 'keep': [], 'proofs': [], 'rules': [], 'memory': self.fired[0]})
                return
        if self.fired:
            self.falha(self.fired[1], 'a circuit that fires a memory has nothing else', 'the memory goes out after it fires; write the rest in another program')

    def v_chamada(self, no):
        if self.moment == WAKE and no.nome in base.EMBUTIDAS and base.EMBUTIDAS[no.nome][0] == 'void' and no.nome not in OWN:
            self.falha(no, f'{no.nome} cannot be inside At(WakeUp)', 'only Fire: the circuit goes out before the first answer')
        return super().v_chamada(no)

    def f_Remember(self, no, slots=SLOTS):
        if not MIN_SLOTS <= slots <= MAX_SLOTS:
            self.falha(no, f'Remember takes from {MIN_SLOTS} to {MAX_SLOTS} places, not {slots}', 'they are what is left in the context after it fires')
        return slots

    def f_Fire(self, no, memory):
        if self.moment != WAKE:
            self.falha(no, 'Fire only works inside At(WakeUp)', 'write At(WakeUp) { Fire(...); }')
        if self.fired:
            self.falha(no, f'this circuit already fires a memory on line {self.fired[1].linha}')
        self.fired = memory, no


base._Leitor, base._Execucao = Reader, Runner


@signals._over('write_circuits')
def write_circuits(old, plan, words=None, directions=None):
    first = plan['circuitos'][0] if plan['circuitos'] else {}
    if first.get('memory'):                                             # it is alone, see roda
        return f"pulse 1\ncircuit {first['name']}\nremember {first['memory']}\nend\n"
    return old(plan, words, directions)
