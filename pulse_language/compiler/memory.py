"""The circuit of a memory: what the conversation leaves in the weights, fired once when the model wakes. Over signals.py.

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

base.TYPES += ('Memory',)
base.RESERVED |= {'Memory', 'WakeUp'}
base.BUILT_IN.update({
    'Remember': ('Memory', [('int', 'slots')], 0),
    'Fire': ('void', [('Memory', 'memory')], 1),
})
pulse.CIRCUIT_WORDS += ('Fire',)


@pulse._extend('_type_hint')
def _swap_hint(old, found, wanted):
    return 'write Remember(32)' if wanted == 'Memory' else old(found, wanted)


@pulse._extend('_write')
def _write_value(old, v, t):
    return f'Remember({v})' if t == 'Memory' else old(v, t)


class Reader(base._Reader):
    def read_statement(self):
        p = self.current
        if not (self.sees('At') and self.peek().value == '(' and self.peek(2).value == 'WakeUp'):
            return super().read_statement()
        self.advance(), self.advance(), self.advance()
        if self.sees(','):
            self.fail('At(WakeUp) takes no time', 'the circuit fires once and goes out')
        self.expect(')')
        return Node('moment', p, moment=WAKE, body=self.read_body())


class Memory(int):
    """Equal slot counts can belong to different Remember calls."""


class Runner(base._Runner):
    def __init__(self, program, context):
        super().__init__(program, context)
        self.memories = []
        self.fired = None

    def run(self):
        plan = super().run()
        circuits = plan.get('circuits', ())
        for c in circuits:
            if c.get('memory') and len(circuits) > 1:
                raise pulse.SourceError(c['line'], 1, f"'{c['name']}' is a memory and has to be the only circuit of its program", 'the others go in and out by themselves, from another file')
        for memory, where in self.memories:
            if not any(c.get('memory') is memory for c in circuits):
                self.warn(where, f'Remember({memory}) is never used by Fire')
        return plan

    def run_circuit(self, node):
        self.fired = None
        try:
            super().run_circuit(node)
        except pulse.SourceError as e:
            if not self.fired or not (e.message == f"the circuit '{node.name}' changes nothing" or 'has no Keep' in e.message):
                raise
            c, self.circuit = self.circuit, None
            if c and not self.rules and not (c['changes'] or c['layers'] or c['always'] or c['proofs'] or c['keep'] or c['between']):
                self.plan['circuits'].append({'name': node.name, 'line': node.line, 'between': None, 'layers': [], 'always': [], 'keep': [], 'proofs': [], 'rules': [], 'memory': self.fired[0]})
                return
        if self.fired:
            self.fail(self.fired[1], 'a circuit that fires a memory has nothing else', 'the memory goes out after it fires; write the rest in another program')

    def v_call(self, node):
        if self.moment == WAKE and node.name in base.BUILT_IN and base.BUILT_IN[node.name][0] == 'void' and node.name not in OWN:
            self.fail(node, f'{node.name} cannot be inside At(WakeUp)', 'only Fire: the circuit goes out before the first answer')
        return super().v_call(node)

    def f_Remember(self, node, slots=SLOTS):
        if not MIN_SLOTS <= slots <= MAX_SLOTS:
            self.fail(node, f'Remember takes from {MIN_SLOTS} to {MAX_SLOTS} places, not {slots}', 'they are what is left in the context after it fires')
        memory = Memory(slots)
        self.memories.append((memory, node))
        return memory

    def f_Fire(self, node, memory):
        if self.moment != WAKE:
            self.fail(node, 'Fire only works inside At(WakeUp)', 'write At(WakeUp) { Fire(...); }')
        if self.fired:
            self.fail(node, f'this circuit already fires a memory on line {self.fired[1].line}')
        self.fired = memory, node


base._Reader, base._Runner = Reader, Runner


@signals._over('write_circuits')
def write_circuits(old, plan, words=None, directions=None):
    first = plan['circuits'][0] if plan['circuits'] else {}
    if first.get('memory'):                                             # it is alone, see run
        return f"pulse 1\ncircuit {first['name']}\nremember {first['memory']}\nend\n"
    return old(plan, words, directions)
