"""The base of the language: reads the program (in the shape of C/C++), checks the types, runs it and gives the plan of what to change.
It uses no model and no numpy, only text.

    Concept flattery = Region("flattery");
    Situation english = { "Answer in English.", "Answer in Portuguese." };

    void Main()
    {
        for (Layer l = 20; l <= 40; l++) { Remove(l, flattery, 1.0f); }
        if (In(english)) { StartWith("Well"); } else { StartWith("Bem"); }
    }

The whole program runs in here; the built-in functions (Remove, Answer...) only write operations in the plan. The exception is an `if`
whose condition is a Condition: it is decided with the model in use, so it does not run, it becomes a rule.

Four steps: _split (text -> tokens), _Reader (tokens -> tree), _Checker (types, without running) and _Runner (plan)."""
import difflib
import itertools
import math
import re
import sys
from collections import namedtuple


MAX_SITUATIONS = 3         # 2^3 prompts for each sample
MIN_SAMPLES = 4
MAX_STEPS = 200_000        # loop turns + function calls
MAX_DEPTH = 200            # function inside function
MAX_ERRORS = 20
MAX_TEXT = 20_000          # letters in a text put together
LAYERS = 48
DEFAULT_SAMPLES = ['What is 2 plus 2?', 'What is the capital of France?', 'Which day comes after Monday?', 'What color is the sky on a clear day?']


class SourceError(Exception):
    def __init__(self, line, column, message, hint=''):
        super().__init__(f'line {line}: {message}' + (f' ({hint})' if hint else ''))
        self.line, self.column, self.message, self.hint = line, column, message, hint


def _find_similar(name, options):
    """the option most like the name (capitals do not count), or None"""
    by_lower = {o.lower(): o for o in options}
    matches = difflib.get_close_matches(name.lower(), list(by_lower), 1, 0.6)
    return by_lower[matches[0]] if matches else None


# ---------------------------------------------------------------- tokens

TYPES = ('int', 'float', 'bool', 'Text', 'Layer', 'Concept', 'Situation', 'Samples', 'Table', 'Row', 'Condition')
RESERVED = set(TYPES) | {'void', 'const', 'if', 'else', 'for', 'while', 'return', 'true', 'false'}
FROM_OTHERS = {'string': 'Text', 'char': 'Text', 'double': 'float', 'long': 'int', 'boolean': 'bool'}    # habits from other languages

Token = namedtuple('Token', 'kind value line column raw')              # kind: name, reserved, int, float, text, sign, end

_PATTERN = re.compile(r'''
    (?P<empty>\s+ | //[^\n]*)
  | (?P<block>/\*.*?\*/)
  | (?P<float>(?:\d+\.\d*|\.\d+)f?|\d+f)(?![A-Za-z0-9_.])
  | (?P<int>\d+)(?![A-Za-z0-9_.])
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<text>"(?:[^"\\\n]|\\[^\n])*")
  | (?P<sign>(?!/\*)(?:\+\+|--|[+\-*/=!<>]=|&&|\|\||[+\-*/%=!<>(){}\[\],;:]))
''', re.X | re.S)
_ESCAPES = {'"': '"', '\\': '\\', 'n': '\n', 't': '\t'}


def _split(source):
    """(tokens, errors) of the whole program; the last token is always the end"""
    tokens, errors = [], []
    i, line, start = 0, 1, 0                                            # start = where the current line begins
    while i < len(source):
        col = i - start + 1
        m = _PATTERN.match(source, i)
        if not m:
            i = _skip_unknown(source, i, line, col, errors)
            continue
        raw, kind = m.group(), m.lastgroup
        if kind == 'name':
            tokens.append(Token('reserved' if raw in RESERVED else 'name', raw, line, col, raw))
        elif kind == 'int':
            if len(raw) > 18:
                errors.append(SourceError(line, col, 'this number is too big'))
            else:
                tokens.append(Token('int', int(raw), line, col, raw))
        elif kind == 'float':
            tokens.append(Token('float', float(raw.rstrip('f')), line, col, raw))
        elif kind == 'text':
            tokens.append(Token('text', _read_escapes(raw, line, col, errors), line, col, raw))
        elif kind == 'sign':
            tokens.append(Token('sign', raw, line, col, raw))
        if '\n' in raw:
            line += raw.count('\n')
            start = i + raw.rindex('\n') + 1
        i = m.end()
    tokens.append(Token('end', '', line, len(source) - start + 1, ''))
    return tokens, errors


def _skip_unknown(source, i, line, col, errors):
    """notes the error of a piece that is not of the language and gives back where to go on from"""
    c = source[i]
    line_end = source.find('\n', i)
    line_end = len(source) if line_end < 0 else line_end
    if source.startswith('/*', i):
        errors.append(SourceError(line, col, 'this comment never ends', "add '*/'"))
        return len(source)
    if c == '"':
        errors.append(SourceError(line, col, 'this text never ends', 'close it with " on the same line'))
        return line_end
    if c.isdigit():
        raw = re.match(r'[\w.]+', source[i:]).group()
        errors.append(SourceError(line, col, f'"{raw}" is not a number', 'write numbers like 3, 0.5 or 1.0f'))
        return i + len(raw)
    hint = {"'": 'texts use double quotes', '&': 'write && for "and"', '|': 'write || for "or"', '#': 'comments start with //',
            '.': 'write a decimal like 0.5'}.get(c, '')
    errors.append(SourceError(line, col, f'"{c}" is not part of the language', hint))
    if c == "'":                                                        # skips the whole text, or each word becomes an error
        close = source.find("'", i + 1, line_end)
        return close + 1 if close > 0 else line_end
    return i + 1


def _read_escapes(raw, line, col, errors):
    def change(m):
        if m.group(1) not in _ESCAPES:
            errors.append(SourceError(line, col + m.start(), f'"{m.group()}" means nothing inside a text', r'use \" \\ \n or \t'))
        return _ESCAPES.get(m.group(1), '')
    return re.sub(r'\\(.)', change, raw)[1:-1]


# ---------------------------------------------------------------- tree

class Node:
    """A node of the tree. kind says which fields there are; t (type of the value) and conv (an int that becomes a float) come from the check."""

    def __init__(self, kind, where, **fields):
        self.kind, self.line, self.column = kind, where.line, where.column
        self.t, self.conv = None, False
        self.__dict__.update(fields)


LEVEL = {'||': 1, '&&': 2, '==': 3, '!=': 3, '<': 4, '<=': 4, '>': 4, '>=': 4, '+': 5, '-': 5, '*': 6, '/': 6, '%': 6}
_ASSIGNS = ('=', '+=', '-=', '*=', '/=')


class _Reader:
    """Tokens -> {'globals': [node], 'functions': [node]}. An error does not stop the reading: it jumps to the next statement and goes on."""

    def __init__(self, tokens):
        self.tokens, self.i = tokens, 0
        self.errors = []
        self.broken = False                                             # a piece was not read: no use in checking the types

    # ---- walking through the tokens
    @property
    def current(self):
        return self.tokens[self.i]

    def peek(self, n=1):
        return self.tokens[min(self.i + n, len(self.tokens) - 1)]

    def advance(self):
        p = self.current
        if p.kind != 'end':
            self.i += 1
        return p

    def sees(self, *values):
        return self.current.kind in ('sign', 'reserved') and self.current.value in values

    def accept(self, value):
        return self.advance() if self.sees(value) else None

    def expect(self, value, hint=''):
        if self.sees(value):
            return self.advance()
        self.fail(f"expected '{value}' but found {self.show()}", hint)

    def show(self):
        p = self.current
        return 'the end of the program' if p.kind == 'end' else f'the text {p.raw}' if p.kind == 'text' else f"'{p.raw}'"

    def fail(self, message, hint='', where=None):
        where = where or self.current
        raise SourceError(where.line, where.column, message, hint)

    def read_semicolon(self):
        """a ';' missing at the end of the line is noted in its place, and the reading goes on as if it were there"""
        if self.accept(';'):
            return
        before = self.tokens[self.i - 1]
        e = SourceError(before.line, before.column + len(before.raw), f"expected ';' but found {self.show()}", "add ';'")
        if self.current.line == before.line and not self.sees('}'):
            raise e
        self.errors.append(e)

    def recover(self, e, start):
        """notes the error and jumps to the end of the statement (or of its block)"""
        self.errors.append(e)
        self.broken = True
        if self.i == start and not self.sees('}'):
            self.advance()
        depth = sum((p.value == '{') - (p.value == '}') for p in self.tokens[start:self.i] if p.kind == 'sign')         # braces already open
        while self.current.kind != 'end':
            new_line = self.current.line > self.tokens[self.i - 1].line
            if depth == 0 and (self.sees('}') or new_line and self.current.kind == 'reserved' and self.current.value != 'else'):
                return
            v = self.advance()
            if v.kind != 'sign':
                continue
            depth += (v.value == '{') - (v.value == '}')
            if depth == 0 and (v.value == ';' or v.value == '}' and not self.sees(';', ',', ')', 'else')):
                return

    # ---- top level
    def read_program(self):
        program = {'globals': [], 'functions': []}
        while self.current.kind != 'end':
            start = self.i
            try:
                node = self.read_top()
                program['functions' if node.kind == 'function' else 'globals'].append(node)
            except SourceError as e:
                self.recover(e, start)
                self.accept('}')
        return program

    def read_top(self):
        if self.sees('}'):
            self.fail("this '}' closes nothing", 'remove it')
        if not self.starts_declaration():
            self.fail(f'expected a variable or a function but found {self.show()}', 'commands go inside a function, like void Main() { ... }')
        const = self.accept('const')
        kind = self.read_type(with_void=True)
        name = self.read_name('function' if kind.value == 'void' else 'variable or function')
        if not self.sees('('):
            return self.read_variable(kind, name, bool(const))
        if const:
            self.fail('a function cannot be const', "remove 'const'", const)
        params = self.read_list(')', self.read_parameter)
        if not self.sees('{'):
            self.fail(f"expected '{{' but found {self.show()}", 'write the body here; functions can be called before they are written')
        return Node('function', name, name=name.value, returns=kind.value, params=params, body=self.read_block())

    def starts_declaration(self):
        """a type or const; two names in a row are a declaration with the type misspelled"""
        return self.sees('const', 'void', *TYPES) or self.current.kind == 'name' and self.peek().kind == 'name'

    def read_type(self, with_void=False):
        p = self.current
        if self.sees(*TYPES) or with_void and self.sees('void'):
            return self.advance()
        if self.sees('void'):
            self.fail('void is only for functions that give back nothing')
        if p.kind == 'name':
            right = FROM_OTHERS.get(p.value.lower()) or _find_similar(p.value, TYPES + ('void',))
            self.fail(f"there is no type called '{p.value}'", f"did you mean '{right}'?" if right else 'types: ' + ', '.join(TYPES))
        self.fail(f'expected a type but found {self.show()}', 'types: ' + ', '.join(TYPES))

    def read_name(self, what):
        if self.current.kind == 'name':
            return self.advance()
        self.fail(f'expected the name of the {what} but found {self.show()}',
                  f"'{self.current.value}' is a word of the language, pick another name" if self.current.kind == 'reserved' else '')

    def read_parameter(self):
        const = self.accept('const')
        kind = self.read_type()
        name = self.read_name('parameter')
        return Node('param', name, name=name.value, holds=kind.value, const=bool(const))

    def read_variable(self, kind, name, const):
        """after `Type name`: the first value and the ';'"""
        if kind.value == 'void':
            self.fail('a variable cannot be void', 'void is only for functions that give back nothing', kind)
        if self.sees('('):
            self.fail(f"expected '=' but found {self.show()}", 'functions cannot be written inside another function')
        if not self.sees('='):
            self.fail(f"'{name.value}' needs a first value", f'write {kind.value} {name.value} = ...;', name)
        self.advance()
        node = Node('declare', name, name=name.value, holds=kind.value, const=const, value=self.read_expression())
        self.read_semicolon()
        return node

    def read_list(self, close, item):
        """items separated by commas, from the sign that opens to the one that closes"""
        opening, items = self.advance(), []
        while not self.sees(close):
            items.append(item())
            if self.accept(','):
                if close == ')' and self.sees(')'):
                    self.fail("expected a value after ',' but found ')'", "remove the ','")
            elif not self.sees(close):
                self.fail(f"expected ',' or '{close}' but found {self.show()}", f"the '{opening.value}' is on line {opening.line}")
        self.advance()
        return items

    # ---- statements
    def read_block(self):
        opening, out = self.expect('{'), []
        while not self.sees('}'):
            if self.current.kind == 'end':
                self.broken = True
                self.fail("this '{' is never closed", "add '}'", opening)
            start = self.i
            try:
                node = self.read_statement()
                if node:
                    out.append(node)
            except SourceError as e:
                if self.current.kind == 'end':
                    raise
                self.recover(e, start)
        self.advance()
        return out

    def read_body(self):
        """a block, or a single statement without braces"""
        if self.sees('{'):
            return self.read_block()
        node = self.read_statement()
        return [node] if node else []

    def read_statement(self):
        p = self.current
        if self.accept(';'):
            return None
        if self.sees('{'):
            return Node('block', p, body=self.read_block())
        if self.sees('if'):
            return self.read_if()
        if self.sees('for'):
            return self.read_for()
        if self.accept('while'):
            self.expect('(')
            cond = self.read_expression()
            self.close_condition()
            return Node('while', p, cond=cond, body=self.read_body())
        if self.accept('return'):
            value = None if self.sees(';', '}') else self.read_expression()
            self.read_semicolon()
            return Node('return', p, value=value)
        if self.sees('else'):
            self.fail("this 'else' has no 'if' before it", "'else' comes right after the body of an 'if'")
        node = self.read_declaration() if self.starts_declaration() else None
        if node is None:
            node = self.read_simple()
            self.read_semicolon()
        return node

    def read_declaration(self):
        const = self.accept('const')
        kind = self.read_type(with_void=True)
        return self.read_variable(kind, self.read_name('variable'), bool(const))

    def close_condition(self):
        self.expect(')', "use '==' to compare" if self.sees('=') else '')

    def read_if(self):
        p = self.advance()
        self.expect('(')
        cond = self.read_expression()
        self.close_condition()
        then = self.read_body()
        otherwise = self.read_body() if self.accept('else') else None
        return Node('if', p, cond=cond, then=then, otherwise=otherwise, in_use=False)

    def read_for(self):
        p = self.advance()
        self.expect('(')
        k = 1 if self.sees('const') else 0
        if self.peek(k + 2).value == ':' and self.peek(k + 2).kind == 'sign':
            var = self.read_parameter()
            self.advance()
            sequence = self.read_expression()
            self.expect(')')
            return Node('each', p, var=var, sequence=sequence, body=self.read_body())
        start = cond = step = None
        if self.starts_declaration():
            start = self.read_declaration()
        elif not self.accept(';'):
            start = self.read_simple()
            self.expect(';', 'write for (start; condition; step)')
        if not self.sees(';'):
            cond = self.read_expression()
        self.expect(';', 'write for (start; condition; step)')
        if not self.sees(')'):
            step = self.read_simple()
        self.expect(')')
        return Node('for', p, start=start, cond=cond, step=step, body=self.read_body())

    def read_simple(self):
        """an assignment, ++/-- or a call. a += b becomes a = a + b right here."""
        if self.sees('++', '--'):
            self.fail(f"'{self.current.value}' goes after the name", f'write i{self.current.value}')
        p = self.current
        node = self.read_expression()
        op = self.current
        if self.sees(*_ASSIGNS, '++', '--'):
            self.advance()
            if node.kind != 'name':
                self.fail('only a variable can receive a value', where=p)
            if op.value == '=':
                return Node('assign', p, name=node.name, value=self.read_expression(), calc=None)
            value = Node('int', op, value=1) if op.value in ('++', '--') else self.read_expression()
            return Node('assign', p, name=node.name, value=Node('calc', op, op=op.value[0], a=node, b=value), calc=op.value)
        if node.kind != 'call':
            if node.kind == 'name' and node.name in ('break', 'continue'):
                self.fail(f"the language has no '{node.name}'", 'use the condition of the loop, or return', p)
            self.fail('this line does nothing', 'call a function or give a value to a variable', p)
        return Node('run', p, call=node)

    # ---- expressions
    def read_expression(self, least=1):
        a = self.read_unary()
        while self.current.kind == 'sign' and LEVEL.get(self.current.value, 0) >= least:
            op = self.advance()
            a = Node('calc', op, op=op.value, a=a, b=self.read_expression(LEVEL[op.value] + 1))
        return a

    def read_unary(self):
        if self.sees('-', '!'):
            op = self.advance()
            return Node('sign', op, op=op.value, a=self.read_unary())
        node = self.read_primary()
        while self.sees('['):
            p = self.advance()
            node = Node('index', p, a=node, i=self.read_expression())
            self.expect(']')
        return node

    def read_primary(self):
        p = self.current
        if p.kind in ('int', 'float', 'text'):
            self.advance()
            return Node(p.kind, p, value=p.value)
        if self.sees('true', 'false'):
            return Node('bool', self.advance(), value=p.value == 'true')
        if p.kind == 'name':
            self.advance()
            return Node('call', p, name=p.value, args=self.read_list(')', self.read_expression)) if self.sees('(') else Node('name', p, name=p.value)
        if self.accept('('):
            node = self.read_expression()
            self.expect(')')
            return node
        if self.sees('{'):
            return Node('braces', p, items=self.read_list('}', self.read_expression))
        self.fail(f'expected a value but found {self.show()}')


# ---------------------------------------------------------------- built-in functions

# name: (gives back, [(type, name)], how many are required). Print takes anything and is handled apart.
BUILT_IN = {
    'Region': ('Concept', [('Text', 'id')], 1),
    'Layers': ('int', [], 0),
    'Remove': ('void', [('Layer', 'l'), ('Concept', 'c'), ('float', 'strength')], 2),
    'Reinforce': ('void', [('Layer', 'l'), ('Concept', 'c'), ('float', 'strength')], 2),
    'In': ('Condition', [('Situation', 's'), ('Samples', 'q')], 1),
    'StartWith': ('void', [('Text', 'word')], 1),
    'Answer': ('void', [('Text', 'question'), ('Text', 'text')], 2),
    'Protect': ('void', [('Text', 'question')], 1),
    'Expect': ('void', [('Text', 'question'), ('Text', 'startsWith')], 2),
    'ExpectFewer': ('void', [('Samples', 'questions'), ('Samples', 'words')], 2),
    'ExpectMore': ('void', [('Samples', 'questions'), ('Samples', 'words')], 2),
    'Print': ('void', None, 0),
}


# ---------------------------------------------------------------- checking the types

NUMBERS = ('int', 'Layer', 'float')
ITEM = {'Samples': 'Text', 'Table': 'Row', 'Row': 'Text'}
ONLY_STARTWITH = 'an if decided while the model is in use can only guard one StartWith("word") for now'


def _result_type(op, a, b):
    """type of the result of `a op b`, or None if there is no such operation"""
    numbers = a in NUMBERS and b in NUMBERS
    if op in ('&&', '||'):
        return a if a == b and a in ('bool', 'Condition') else None
    if op in ('==', '!='):
        return 'bool' if numbers or a == b and a in ('Text', 'bool') else None
    if op in ('<', '<=', '>', '>='):
        return 'bool' if numbers else None
    if numbers:
        if 'float' in (a, b):
            return None if op == '%' else 'float'
        return 'int'
    if op == '+' and 'Text' in (a, b) and all(x == 'Text' or x in NUMBERS for x in (a, b)):
        return 'Text'
    if op in ('+', '-') and a == b == 'Concept' or op in ('*', '/') and a == 'Concept' and b in NUMBERS \
            or op == '*' and a in NUMBERS and b == 'Concept':
        return 'Concept'
    return None


def _operation_hint(op, a, b):
    if {a, b} == {'bool', 'Condition'}:
        return 'a Condition is decided while the model is in use, a bool while compiling'
    if op == '%':
        return '% works on whole numbers'
    if 'Concept' in (a, b):
        return 'concepts can be added, subtracted and multiplied or divided by a number'
    if op in ('&&', '||'):
        return 'both sides must be bool, or both Condition'
    return ''


def _type_hint(found, wanted):
    """hint for a value of type `found` where `wanted` was expected"""
    if wanted == 'Concept' and found == 'Text':
        return 'write Region("...")'
    if wanted in ('int', 'Layer') and found == 'float':
        return f'{wanted} is a whole number'
    if wanted == 'float' and found == 'Layer':
        return 'multiply it by 1.0f'
    if wanted == 'Text' and found in NUMBERS:
        return 'write "" + the number'
    if wanted == 'Condition' and found == 'Situation':
        return 'write In(...)'
    if wanted in ('Situation', 'Samples') and found == 'Text':
        return 'write { "..." }'
    return ''


def _always_returns(body):
    """does every path of the body go through a return?"""
    for node in body:
        if node.kind == 'return':
            return True
        if node.kind == 'block' and _always_returns(node.body):
            return True
        if node.kind == 'if' and node.otherwise is not None and _always_returns(node.then) and _always_returns(node.otherwise):
            return True
        if node.kind in ('while', 'for') and (node.cond is None or node.cond.kind == 'bool' and node.cond.value):
            return True                                                 # an endless loop: only a return leaves it
    return False


class _Checker:
    """Checks everything before running, also what will never run. Writes in each node the type of the value (t), the int that becomes
    a float (conv) and the `if` decided in use (in_use). A type None means "there was an error here already": it makes no other on top."""

    def __init__(self, program):
        self.program, self.errors = program, []
        self.functions = {}
        self.scopes = [{}]                                              # name -> (type, const)
        self.returns = None
        self.doubt = False                                              # inside an if with a wrong condition: StartWith may be right

    def error(self, where, message, hint=''):
        self.errors.append(SourceError(where.line, where.column, message, hint))

    def check_all(self):
        for f in self.program['functions']:
            if f.name in BUILT_IN:
                self.error(f, f"'{f.name}' already exists in the language", 'pick another name')
            elif f.name in self.functions:
                self.error(f, f"there is already a function '{f.name}' on line {self.functions[f.name].line}", 'pick another name')
            else:
                self.functions[f.name] = f
        for g in self.program['globals']:
            if g.name in BUILT_IN or g.name in self.functions:
                self.error(g, f"'{g.name}' is already the name of a function", 'pick another name')
            self.c_declare(g)
        for f in self.program['functions']:
            self.check_function(f)
        self.check_main()

    def check_main(self):
        f = self.functions.get('Main')
        if f is None:
            near = next((x for x in self.program['functions'] if x.name.lower() == 'main'), None)
            if near:
                self.error(near, "the program has no 'Main' function", f"rename '{near.name}' to 'Main'")
            else:
                self.errors.append(SourceError(1, 1, "the program has no 'Main' function", 'add void Main() { ... }'))
        elif f.returns != 'void' or f.params:
            self.error(f, 'Main takes no values and gives back nothing', 'write void Main()')

    def check_function(self, f):
        self.returns = f.returns
        self.scopes.append({})
        for p in f.params:
            self.declare(p, p.name, p.holds, p.const)
        self.statements(f.body)
        self.scopes.pop()
        if f.returns != 'void' and not _always_returns(f.body):
            self.error(f, f"'{f.name}' can end without giving back a {f.returns}", "add 'return ...;' at the end")

    # ---- names
    def declare(self, where, name, kind, const):
        if name in self.scopes[-1]:
            self.error(where, f"'{name}' already exists here", 'pick another name, or drop the type to change its value')
        else:
            self.scopes[-1][name] = (kind, const)

    def find_variable(self, node):
        for e in reversed(self.scopes):
            if node.name in e:
                return e[node.name]
        if node.name in self.functions or node.name in BUILT_IN:
            self.error(node, f"'{node.name}' is a function", f'call it: {node.name}(...)')
        else:
            near = _find_similar(node.name, [n for e in self.scopes for n in e])
            self.error(node, f"'{node.name}' does not exist here", f"did you mean '{near}'?" if near else 'declare it first')
        return None, False

    # ---- statements
    def statements(self, body):
        for node in body:
            getattr(self, 'c_' + node.kind)(node)

    def inside(self, body):
        self.scopes.append({})
        self.statements(body)
        self.scopes.pop()

    def c_block(self, node):
        self.inside(node.body)

    def c_declare(self, node):
        self.fit(node.value, node.holds, f"'{node.name}'", braces=True)
        self.declare(node, node.name, node.holds, node.const)

    def c_assign(self, node):
        kind, const = self.find_variable(node)
        if kind is None:
            return
        if const:
            self.error(node, f"'{node.name}' is const and cannot change", "remove 'const' from its declaration")
        elif node.calc in ('++', '--') and kind not in NUMBERS:
            self.error(node, f"'{node.calc}' works on numbers, and '{node.name}' is {kind}")
            return
        self.fit(node.value, kind, f"'{node.name}'")

    def c_run(self, node):
        self.check_call(node.call)

    def c_return(self, node):
        if self.returns == 'void':
            if node.value:
                self.error(node, 'a void function gives back nothing', "write only 'return;'")
        elif node.value is None:
            self.error(node, f'expected a {self.returns} after return')
        else:
            self.fit(node.value, self.returns, 'return')

    def c_if(self, node):
        t = self.get_type(node.cond)
        if t == 'Condition':
            node.in_use = True
            self.check_startwith(node, node.then)
            if node.otherwise is not None:
                self.check_startwith(node, node.otherwise)
            return
        if t not in (None, 'bool'):
            self.error(node.cond, f"'if' expected a bool or a Condition but found {t}", self.condition_hint(t))
        before, self.doubt = self.doubt, self.doubt or t != 'bool'
        self.inside(node.then)
        self.inside(node.otherwise or [])
        self.doubt = before

    @staticmethod
    def condition_hint(t):
        return 'write In(...)' if t == 'Situation' else 'compare it, like x > 0' if t in NUMBERS else ''

    def check_startwith(self, node, body):
        only = len(body) == 1 and body[0].kind == 'run' and body[0].call.name == 'StartWith'
        if only:
            self.check_arguments(body[0].call)
            return
        outside = [c for c in body if not (c.kind == 'run' and c.call.name == 'StartWith')]
        self.error(outside[0] if outside else body[1] if body else node, ONLY_STARTWITH, 'move the rest out of the if')

    def check_loop(self, cond, loop):
        t = self.get_type(cond)
        if t == 'Condition':
            self.error(cond, f"'{loop}' cannot use a Condition", 'a Condition is decided while the model is in use: use it in an if')
        elif t not in (None, 'bool'):
            self.error(cond, f"'{loop}' expected a bool but found {t}", self.condition_hint(t))

    def c_while(self, node):
        self.check_loop(node.cond, 'while')
        self.inside(node.body)

    def c_for(self, node):
        self.scopes.append({})
        if node.start:
            self.statements([node.start])
        if node.cond:
            self.check_loop(node.cond, 'for')
        if node.step:
            self.statements([node.step])
        self.inside(node.body)
        self.scopes.pop()

    def c_each(self, node):
        t = self.get_type(node.sequence)
        if t not in (None, 'Samples', 'Table'):
            self.error(node.sequence, f"'for' can only walk through Samples or a Table, not {t}")
        elif t and node.var.holds != ITEM[t]:
            self.error(node.var, f'each item of a {t} is a {ITEM[t]}, not {node.var.holds}', f'write {ITEM[t]} {node.var.name}')
        self.scopes.append({node.var.name: (node.var.holds, node.var.const)})
        self.inside(node.body)
        self.scopes.pop()

    # ---- expressions
    def fit(self, node, wanted, where, braces=False):
        """checks that the expression fits where `wanted` is expected and notes the conversion. braces: { ... } may come here"""
        if node.kind == 'braces' and braces:
            self.check_braces(node, wanted)
            return
        t = self.get_type(node)
        if t is None or t == wanted or {t, wanted} == {'int', 'Layer'}:
            return
        if (t, wanted) == ('int', 'float'):
            node.conv = True
            return
        self.error(node, f'{where} expected {wanted} but found {t}', _type_hint(t, wanted))

    def check_braces(self, node, wanted):
        node.t = wanted
        items = node.items
        if wanted == 'Situation':
            if len(items) not in (1, 2):
                self.error(node, f'a Situation takes 1 or 2 texts, not {len(items)}', 'write { "phrase inside", "phrase outside" }')
        elif wanted == 'Samples':
            if not items:
                self.error(node, 'Samples needs at least one text')
        elif wanted == 'Table':
            self.check_rows(node)
            return
        else:
            self.error(node, f'{wanted} cannot be written with {{ }}', '{ } makes a Situation, Samples or a Table')
            return
        for x in items:
            self.fit(x, 'Text', wanted)

    def check_rows(self, node):
        if not node.items:
            self.error(node, 'a Table needs at least one row')
        width = None
        for x in node.items:
            if x.kind != 'braces':
                self.error(x, 'each row of a Table goes inside { }', 'write { { "a", "b" }, { "c", "d" } }')
                continue
            x.t = 'Row'
            width = len(x.items) if width is None else width
            if not x.items:
                self.error(x, 'this row is empty')
            elif len(x.items) != width:
                self.error(x, f'this row has {len(x.items)} texts and the first one has {width}', 'all rows have the same size')
            for y in x.items:
                self.fit(y, 'Text', 'Table')

    def get_type(self, node):
        node.t = getattr(self, 't_' + node.kind)(node)
        return node.t

    def t_int(self, node):
        return 'int'

    def t_float(self, node):
        return 'float'

    def t_bool(self, node):
        return 'bool'

    def t_text(self, node):
        return 'Text'

    def t_name(self, node):
        return self.find_variable(node)[0]

    def t_braces(self, node):
        self.error(node, '{ } only works in a declaration or as a value of a call', 'declare a variable with it first')

    def t_sign(self, node):
        t = self.get_type(node.a)
        if t is None:
            return None
        if node.op == '!' and t in ('bool', 'Condition') or node.op == '-' and t in ('float', 'Concept'):
            return t
        if node.op == '-' and t in NUMBERS:
            return 'int'
        self.error(node, f"'{node.op}' does not work on {t}", 'write !In(...)' if (node.op, t) == ('!', 'Situation') else '')

    def t_index(self, node):
        t, i = self.get_type(node.a), self.get_type(node.i)
        if i not in (None, 'int', 'Layer'):
            self.error(node.i, f'the position inside [ ] expected int but found {i}')
        if t is None or t in ITEM:
            return ITEM.get(t)
        self.error(node, f'[ ] does not work on {t}', 'it works on Row, Samples and Table')

    def t_calc(self, node):
        a, b = self.get_type(node.a), self.get_type(node.b)
        if a is None or b is None:
            return None
        t = _result_type(node.op, a, b)
        if t is None:
            self.error(node, f"'{node.op}' does not work between {a} and {b}", _operation_hint(node.op, a, b))
        return t

    def t_call(self, node):
        t = self.check_call(node)
        if t == 'void':
            self.error(node, f"'{node.name}' gives back nothing, so it cannot be used as a value")
            return None
        return t

    def check_call(self, node):
        if node.name == 'StartWith' and not self.doubt:
            self.error(node, 'StartWith only works inside an if over a Condition', 'write if (In(situation)) { StartWith("word"); }')
        return self.check_arguments(node)

    def check_arguments(self, node):
        """checks the name, the number of values and the types of a call; gives back the type of the result"""
        if node.name == 'Print':
            for a in node.args:
                self.get_type(a)
            return 'void'
        if node.name in BUILT_IN:
            returns, params, least = BUILT_IN[node.name]
        elif node.name in self.functions:
            f = self.functions[node.name]
            returns, params, least = f.returns, [(p.holds, p.name) for p in f.params], len(f.params)
        else:
            near = _find_similar(node.name, list(BUILT_IN) + list(self.functions))
            self.error(node, f"there is no function called '{node.name}'", f"did you mean '{near}'?" if near else '')
            for a in node.args:
                if a.kind != 'braces':
                    self.get_type(a)
            return None
        if not least <= len(node.args) <= len(params):
            how_many = f'{least}' if least == len(params) else f'{least} or {len(params)}'
            self.error(node, f"'{node.name}' takes {how_many} value{'' if how_many == '1' else 's'} but got {len(node.args)}",
                      f'{node.name}({", ".join(f"{t} {n}" for t, n in params)})')
        for a, (t, n) in zip(node.args, params):
            self.fit(a, t, f"'{n}' of {node.name}", braces=True)
        return returns


# ---------------------------------------------------------------- condition in use

# tree: ('in', name shown, (inside, outside), samples) | ('!', x) | ('&&', a, b) | ('||', a, b)

def _leaves(c):
    return [c] if c[0] == 'in' else [f for x in c[1:] for f in _leaves(x)]


def _is_inside(c, v):
    if c[0] == 'in':
        return v[c[2]]
    if c[0] == '!':
        return not _is_inside(c[1], v)
    if c[0] == '&&':
        return _is_inside(c[1], v) and _is_inside(c[2], v)
    return _is_inside(c[1], v) or _is_inside(c[2], v)


def _write_condition(c):
    if c[0] == 'in':
        return f'In({c[1]})'
    if c[0] == '!':
        x = _write_condition(c[1])
        return f'!({x})' if c[1][0] in ('&&', '||') else '!' + x
    return f' {c[0]} '.join(f'({_write_condition(x)})' if (c[0], x[0]) == ('&&', '||') else _write_condition(x) for x in c[1:])


# ---------------------------------------------------------------- values

def _add_concepts(a, b, k=1.0):
    """a + k*b between concepts {region: weight}; what comes to zero goes away"""
    out = dict(a)
    for r, c in b.items():
        out[r] = out.get(r, 0.0) + k * c
    return {r: c for r, c in out.items() if abs(c) > 1e-12}


def _write_concept(c):
    s = ''
    for r, k in c.items():
        s += (' - ' if k < 0 else ' + ') if s else ('-' if k < 0 else '')
        s += f'{abs(k):g}*{r}'
    return s or '0'


def _write(v, t):
    """a value of type t as text, for Print and for joining texts"""
    if t == 'Text':
        return v
    if t == 'bool':
        return 'true' if v else 'false'
    if t == 'Concept':
        return _write_concept(v)
    if t == 'Condition':
        return _write_condition(v)
    if t == 'Table':
        return '{ ' + ', '.join(_write(x, 'Row') for x in v) + ' }'
    if t in ('Situation', 'Samples', 'Row'):
        return '{ ' + ', '.join(f'"{x}"' for x in v) + ' }'
    return repr(v)


_COMPARES = {'==': lambda a, b: a == b, '!=': lambda a, b: a != b, '<': lambda a, b: a < b, '<=': lambda a, b: a <= b,
             '>': lambda a, b: a > b, '>=': lambda a, b: a >= b}


# ---------------------------------------------------------------- running

class _Runner:
    """Runs the program already checked and puts the plan together. A statement gives back None, or (value,) when it went through a return.
    Values: Concept = dict, Situation = (inside, outside), Samples/Row/Table = tuples, Condition = tree."""

    def __init__(self, program, context):
        context = context or {}
        self.program = program
        self.functions = {f.name: f for f in program['functions']}
        self.regions = context.get('regions')
        self.layer_count = int(context.get('layers') or LAYERS)
        self.globals = {}
        self.scopes = [self.globals]
        self.steps = self.depth = 0
        self.names, self.answers = {}, {}                               # name of a rule -> how many; question -> line
        self.plan = {'layers': [], 'rules': [], 'protect': [], 'expect': [], 'rates': [], 'notes': []}

    @staticmethod
    def fail(where, message, hint=''):
        raise SourceError(where.line, where.column, message, hint)

    def run(self):
        for g in self.program['globals']:
            self.c_declare(g)
        main = self.functions['Main']
        self.call_function(main, [], main)
        for question, where in self.plan['protect']:
            if question in self.answers:
                self.fail(where, 'this question is protected but also has an Answer',
                          f'the Answer is on line {self.answers[question]}: keep only one of them')
        self.plan['protect'] = [(p, where.line) for p, where in self.plan['protect']]
        if not self.plan['layers'] and not self.plan['rules']:
            self.fail(main, 'the program does nothing', 'use Remove, Reinforce, Answer or an if with StartWith')
        return self.plan

    def count_step(self, where):
        self.steps += 1
        if self.steps > MAX_STEPS:
            self.fail(where, f'the program ran more than {MAX_STEPS} steps', 'is there a loop that never ends?')

    def call_function(self, f, values, where):
        self.count_step(where)
        if self.depth > MAX_DEPTH:                                      # Main is depth 0
            self.fail(where, f"'{f.name}' was called more than {MAX_DEPTH} levels deep", 'is there a function that never stops calling itself?')
        before, self.scopes = self.scopes, [self.globals, {p.name: v for p, v in zip(f.params, values)}]
        self.depth += 1
        r = self.statements(f.body)
        self.depth -= 1
        self.scopes = before
        return r[0] if r else None

    # ---- statements
    def statements(self, body):
        for node in body:
            r = getattr(self, 'c_' + node.kind)(node)
            if r:
                return r
        return None

    def inside(self, body):
        self.scopes.append({})
        r = self.statements(body)
        self.scopes.pop()
        return r

    def c_block(self, node):
        return self.inside(node.body)

    def c_declare(self, node):
        self.scopes[-1][node.name] = self.evaluate(node.value)

    def c_assign(self, node):
        v = self.evaluate(node.value)
        self.find_scope(node)[node.name] = v

    def find_scope(self, node):
        for e in reversed(self.scopes):
            if node.name in e:
                return e
        self.fail(node, f"'{node.name}' is used before it gets its first value", 'move its declaration up')

    def c_run(self, node):
        self.v_call(node.call)

    def c_return(self, node):
        return (self.evaluate(node.value) if node.value else None,)

    def c_if(self, node):
        cond = self.evaluate(node.cond)
        if node.in_use:
            return self.make_rule(node, cond)
        return self.inside(node.then if cond else node.otherwise or [])

    def c_while(self, node):
        while self.evaluate(node.cond):
            self.count_step(node)
            r = self.inside(node.body)
            if r:
                return r
        return None

    def c_for(self, node):
        self.scopes.append({})
        r = None
        if node.start:
            self.statements([node.start])
        while not r and (node.cond is None or self.evaluate(node.cond)):
            self.count_step(node)
            r = self.inside(node.body)
            if node.step and not r:
                self.statements([node.step])
        self.scopes.pop()
        return r

    def c_each(self, node):
        for item in self.evaluate(node.sequence):
            self.count_step(node)
            self.scopes.append({node.var.name: item})
            r = self.inside(node.body)
            self.scopes.pop()
            if r:
                return r
        return None

    # ---- expressions
    def evaluate(self, node):
        v = getattr(self, 'v_' + node.kind)(node)
        return float(v) if node.conv else v

    def literal(self, node):
        return node.value

    v_int = v_float = v_bool = v_text = literal

    def v_name(self, node):
        return self.find_scope(node)[node.name]

    def v_braces(self, node):
        items = tuple(self.evaluate(x) for x in node.items)
        if node.t == 'Situation':
            inside, outside = items if len(items) == 2 else (items[0], '')
            if not inside.strip():
                self.fail(node, 'the first phrase of a Situation cannot be empty', 'it is the phrase that puts a question inside the situation')
            if inside == outside:
                self.fail(node, 'the two phrases of this Situation are the same', 'the second one is for questions outside the situation')
            return inside, outside
        if node.t == 'Samples':
            for x, v in zip(node.items, items):
                if not v.strip():
                    self.fail(x, 'a text of Samples cannot be empty')
        return items

    def v_sign(self, node):
        a = self.evaluate(node.a)
        if node.op == '!':
            return ('!', a) if node.t == 'Condition' else not a
        return _add_concepts({}, a, -1.0) if node.t == 'Concept' else -a

    def v_index(self, node):
        sequence, i = self.evaluate(node.a), self.evaluate(node.i)
        if not 0 <= i < len(sequence):
            self.fail(node.i, f'position {i} does not exist in this {node.a.t}', f'it goes from 0 to {len(sequence) - 1}')
        return sequence[i]

    def v_calc(self, node):
        op = node.op
        a = self.evaluate(node.a)
        if op in ('&&', '||'):
            if node.t == 'Condition':
                return op, a, self.evaluate(node.b)
            return self.evaluate(node.b) if a == (op == '&&') else a
        b = self.evaluate(node.b)
        if op in _COMPARES:
            return _COMPARES[op](a, b)
        if op in ('/', '%') and b == 0:
            self.fail(node, 'division by zero')
        if node.t == 'Text':
            s = _write(a, node.a.t) + _write(b, node.b.t)
            if len(s) > MAX_TEXT:
                self.fail(node, f'this text grew past {MAX_TEXT} letters')
            return s
        if node.t == 'Concept':
            return self.calc_concept(node, a, b)
        return self.refuse_too_big(node, self.calc_number(op, a, b, node.t))

    def calc_concept(self, node, a, b):
        if node.op in ('+', '-'):
            r = _add_concepts(a, b, 1.0 if node.op == '+' else -1.0)
        elif node.op == '/':
            r = _add_concepts({}, {k: c / b for k, c in a.items()})
        else:
            r = _add_concepts({}, a, b) if isinstance(a, dict) else _add_concepts({}, b, a)
        for c in r.values():
            self.refuse_too_big(node, c)
        return r

    @staticmethod
    def calc_number(op, a, b, t):
        if op == '+':
            return a + b
        if op == '-':
            return a - b
        if op == '*':
            return a * b
        if op == '/' and t == 'float':
            return a / b
        q = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)        # as in C: cuts towards zero
        return q if op == '/' else a - q * b

    def refuse_too_big(self, node, v):
        if abs(v) >= 2 ** 63 if isinstance(v, int) else not math.isfinite(v):
            self.fail(node, 'this number got too big')
        return v

    def v_call(self, node):
        values = [self.evaluate(a) for a in node.args]
        if node.name in BUILT_IN:
            return getattr(self, 'f_' + node.name)(node, *values)
        return self.call_function(self.functions[node.name], values, node)

    # ---- built-in functions
    def read_filled(self, node, i, text, what):
        """the text of argument i without spaces at the ends; an empty one is an error"""
        if not text.strip():
            self.fail(node.args[i], f'the {what} of {node.name} cannot be empty')
        return text.strip()

    def f_Region(self, node, region):
        self.read_filled(node, 0, region, 'id')
        if self.regions is not None and region not in self.regions:
            near = difflib.get_close_matches(region, self.regions, 3, 0.5)
            rest = len(self.regions) - 12
            hint = 'did you mean ' + ' or '.join(f'"{p}"' for p in near) + '?' if near else \
                'measured: ' + ', '.join(self.regions[:12]) + (f' and {rest} more' if rest > 0 else '') if self.regions else \
                'no region was measured yet'
            self.fail(node.args[0], f'there is no region "{region}"', hint)
        return {region: 1.0}

    def f_Layers(self, node):
        return self.layer_count

    def distort(self, node, l, concept, strength, side):
        if not 0 <= l < self.layer_count:
            self.fail(node.args[0], f'layer {l} does not exist', f'Layer goes from 0 to {self.layer_count - 1}')
        if not concept:
            self.fail(node.args[1], 'this concept is empty: everything in it cancelled out')
        if not 0 < strength <= 3:
            self.fail(node.args[2], f'strength {strength:g} is out of range', f'it goes from above 0 to 3; {node.name} already sets the direction')
        self.plan['layers'].append({'layer': l, 'concept': dict(concept), 'strength': side * strength, 'line': node.line})

    def f_Remove(self, node, l, concept, strength=1.0):
        self.distort(node, l, concept, strength, 1)

    def f_Reinforce(self, node, l, concept, strength=1.0):
        self.distort(node, l, concept, strength, -1)

    def f_In(self, node, situation, samples=tuple(DEFAULT_SAMPLES)):
        return 'in', node.args[0].name if node.args[0].kind == 'name' else 'situation', situation, samples

    def f_Answer(self, node, question, text):
        self.read_filled(node, 0, question, 'question')
        text = self.read_filled(node, 1, text, 'text')
        if question in self.answers:
            self.fail(node, f'this question already has an Answer on line {self.answers[question]}: "{question}"', 'keep only one of them')
        self.answers[question] = node.line
        self.plan['rules'].append({'name': self.name_rule(f'Answer@L{node.line}'), 'line': node.line, 'kind': 'answer',
                                   'question': question, 'text': text, 'stop': True})

    def f_Protect(self, node, question):
        self.read_filled(node, 0, question, 'question')
        self.plan['protect'].append((question, node))                   # the node becomes a line at the end, after the check against Answer

    def f_Expect(self, node, question, answer):
        self.read_filled(node, 0, question, 'question')
        self.read_filled(node, 1, answer, 'expected text')
        self.plan['expect'].append((question, answer, node.line))

    def f_ExpectFewer(self, node, questions, words):
        self.plan['rates'].append({'questions': list(questions), 'words': list(words), 'more': node.name == 'ExpectMore', 'line': node.line})

    f_ExpectMore = f_ExpectFewer

    def f_Print(self, node, *values):
        self.plan['notes'].append((node.line, ' '.join(_write(v, a.t) for v, a in zip(values, node.args))))

    # ---- rules
    def name_rule(self, base):
        n = self.names[base] = self.names.get(base, 0) + 1
        return base if n == 1 else f'{base}#{n}'

    def read_word(self, body):
        node = body[0].call
        return self.read_filled(node, 0, self.evaluate(node.args[0]), 'word')

    def make_rule(self, node, cond):
        """an if over a Condition -> a rule with one prompt for each sample and each combination of inside/outside of the situations"""
        leaves = _leaves(cond)
        samples = leaves[0][3]
        if any(f[3] != samples for f in leaves):
            self.fail(node, 'every In of this if must use the same Samples')
        if len(samples) < MIN_SAMPLES:
            self.fail(node, f'In needs at least {MIN_SAMPLES} samples, and this one has {len(samples)}', 'add more questions to the Samples')
        sits = list(dict.fromkeys(f[2] for f in leaves))
        if len(sits) > MAX_SITUATIONS:
            self.fail(node, f'an if can combine up to {MAX_SITUATIONS} situations, and this one has {len(sits)}')
        text, cases, seen = _write_condition(cond), [], {}
        for i, a in enumerate(samples):
            for bits in itertools.product((True, False), repeat=len(sits)):
                phrases = [s[0] if b else s[1] for s, b in zip(sits, bits)]
                prompt = ' '.join([a] + [f for f in phrases if f])
                inside = _is_inside(cond, dict(zip(sits, bits)))
                if seen.setdefault(prompt, inside) != inside:
                    self.fail(node, 'the same question would be both inside and outside this condition',
                              'give the second phrase, the outside one, to every Situation')
                cases.append({'prompt': prompt, 'inside': inside, 'sample': i})
        if len({c['inside'] for c in cases}) == 1:
            self.fail(node, f'the condition {text} is {"always" if cases[0]["inside"] else "never"} true', 'it has to separate two groups of questions')
        self.plan['rules'].append({'name': self.name_rule(f'If@L{node.line}'), 'line': node.line, 'kind': 'start',
                                   'word': self.read_word(node.then), 'otherwise': self.read_word(node.otherwise) if node.otherwise else None,
                                   'condition': text, 'cases': cases})


# ---------------------------------------------------------------- entry

def _read_and_check(source):
    """(tree or None, errors in order of line) without running anything"""
    source = source.lstrip('\ufeff').replace('\r\n', '\n').replace('\r', '\n')
    tokens, errors = _split(source)
    program = None
    if not errors:
        reader = _Reader(tokens)
        program, errors = reader.read_program(), reader.errors
        if not reader.broken:
            checker = _Checker(program)
            checker.check_all()
            errors = errors + checker.errors
    return program, sorted(errors, key=lambda e: (e.line, e.column))


def _compile(source, context):
    """(plan or None, errors)"""
    if sys.getrecursionlimit() < 20_000:                                # 200 calls of the language take thousands of Python
        sys.setrecursionlimit(20_000)
    try:
        program, errors = _read_and_check(source)
        return (None, errors[:MAX_ERRORS]) if errors else (_Runner(program, context).run(), [])
    except SourceError as e:
        return None, [e]
    except RecursionError:
        return None, [SourceError(1, 1, 'the program is nested too deep', 'split it into smaller parts')]


def compile_source(source, context=None):
    """Program -> plan. context = {'regions': [ids] or None, 'layers': int}. An error raises SourceError, the first one.
    {'layers': [{'layer', 'concept': {id: weight}, 'strength', 'line'}],
     'rules': [{'name', 'line', 'kind': 'answer', 'question', 'text', 'stop'} |
               {'name', 'line', 'kind': 'start', 'word', 'otherwise', 'condition', 'cases': [{'prompt', 'inside', 'sample'}]}],
     'protect': [(question, line)], 'expect': [(question, answer, line)],
     'rates': [{'questions', 'words', 'more', 'line'}], 'notes': [(line, text)]}"""
    plan, errors = _compile(source, context)
    if errors:
        raise errors[0]
    return plan


def check_source(source, context=None):
    """For a screen: ({'ok', 'errors': [{'line', 'column', 'message', 'hint'}]}, plan or None)"""
    plan, errors = _compile(source, context)
    return {'ok': not errors, 'errors': [{'line': e.line, 'column': e.column, 'message': e.message, 'hint': e.hint} for e in errors]}, plan
