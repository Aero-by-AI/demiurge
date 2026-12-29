"""Frente da Linguagem: le o programa (forma de C/C++, em ingles), confere os tipos, executa e devolve o plano de compilacao.
Nao usa o modelo nem numpy: so texto. Quem transforma o plano em pesos e o linguagem.py.

    Concept flattery = Region("heretic_bajulacao");
    Situation english = { "Answer in English.", "Answer in Portuguese." };

    void Main()
    {
        for (Layer l = 20; l <= 40; l++) { Remove(l, flattery, 1.0f); }
        if (In(english)) { StartWith("Well"); } else { StartWith("Bem"); }
    }

O programa inteiro roda aqui dentro; as funcoes embutidas (Remove, Answer...) so anotam operacoes no plano. A excecao e o `if`
cuja condicao e do tipo Condition: ele e decidido com o modelo em uso, entao nao roda, vira uma regra.

Quatro passos: _separa (texto -> pedacos), _Leitor (pedacos -> arvore), _Conferencia (tipos, sem executar) e _Execucao (plano)."""
import difflib
import itertools
import math
import re
import sys
from collections import namedtuple


MAX_SITUACOES = 3          # 2^3 pedidos por amostra
MIN_AMOSTRAS = 4
MAX_PASSOS = 200_000       # voltas de laco + chamadas de funcao
MAX_FUNDO = 200            # funcao dentro de funcao
MAX_ERROS = 20
MAX_TEXTO = 20_000         # letras num texto montado
CAMADAS = 48
ling_frente_PADRAO = ['What is 2 plus 2?', 'What is the capital of France?', 'Which day comes after Monday?', 'What color is the sky on a clear day?']


class ErroFonte(Exception):
    def __init__(self, linha, coluna, msg, dica=''):
        super().__init__(f'line {linha}: {msg}' + (f' ({dica})' if dica else ''))
        self.linha, self.coluna, self.msg, self.dica = linha, coluna, msg, dica


def _parecido(nome, opcoes):
    """a opcao mais parecida com o nome (sem ligar para maiusculas), ou None"""
    mapa = {o.lower(): o for o in opcoes}
    achado = difflib.get_close_matches(nome.lower(), list(mapa), 1, 0.6)
    return mapa[achado[0]] if achado else None


# ---------------------------------------------------------------- pedacos

TIPOS = ('int', 'float', 'bool', 'Text', 'Layer', 'Concept', 'Situation', 'Samples', 'Table', 'Row', 'Condition')
RESERVADAS = set(TIPOS) | {'void', 'const', 'if', 'else', 'for', 'while', 'return', 'true', 'false'}
DE_OUTRAS = {'string': 'Text', 'char': 'Text', 'double': 'float', 'long': 'int', 'boolean': 'bool'}      # habito de outras linguagens

Pedaco = namedtuple('Pedaco', 'tipo valor linha coluna cru')            # tipo: nome, reservada, int, float, texto, sinal, fim

_PADRAO = re.compile(r'''
    (?P<vazio>\s+ | //[^\n]*)
  | (?P<bloco>/\*.*?\*/)
  | (?P<float>(?:\d+\.\d*|\.\d+)f?|\d+f)(?![A-Za-z0-9_.])
  | (?P<int>\d+)(?![A-Za-z0-9_.])
  | (?P<nome>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<texto>"(?:[^"\\\n]|\\[^\n])*")
  | (?P<sinal>(?!/\*)(?:\+\+|--|[+\-*/=!<>]=|&&|\|\||[+\-*/%=!<>(){}\[\],;:]))
''', re.X | re.S)
_ESCAPES = {'"': '"', '\\': '\\', 'n': '\n', 't': '\t'}


def _separa(fonte):
    """(pedacos, erros) do programa inteiro; o ultimo pedaco e sempre o fim"""
    pedacos, erros = [], []
    i, linha, inicio = 0, 1, 0                                          # inicio = onde comeca a linha atual
    while i < len(fonte):
        col = i - inicio + 1
        m = _PADRAO.match(fonte, i)
        if not m:
            i = _estranho(fonte, i, linha, col, erros)
            continue
        cru, tipo = m.group(), m.lastgroup
        if tipo == 'nome':
            pedacos.append(Pedaco('reservada' if cru in RESERVADAS else 'nome', cru, linha, col, cru))
        elif tipo == 'int':
            if len(cru) > 18:
                erros.append(ErroFonte(linha, col, 'this number is too big'))
            else:
                pedacos.append(Pedaco('int', int(cru), linha, col, cru))
        elif tipo == 'float':
            pedacos.append(Pedaco('float', float(cru.rstrip('f')), linha, col, cru))
        elif tipo == 'texto':
            pedacos.append(Pedaco('texto', _sem_escapes(cru, linha, col, erros), linha, col, cru))
        elif tipo == 'sinal':
            pedacos.append(Pedaco('sinal', cru, linha, col, cru))
        if '\n' in cru:
            linha += cru.count('\n')
            inicio = i + cru.rindex('\n') + 1
        i = m.end()
    pedacos.append(Pedaco('fim', '', linha, len(fonte) - inicio + 1, ''))
    return pedacos, erros


def _estranho(fonte, i, linha, col, erros):
    """anota o erro de um trecho que nao e da linguagem e devolve de onde continuar"""
    c = fonte[i]
    fim_linha = fonte.find('\n', i)
    fim_linha = len(fonte) if fim_linha < 0 else fim_linha
    if fonte.startswith('/*', i):
        erros.append(ErroFonte(linha, col, 'this comment never ends', "add '*/'"))
        return len(fonte)
    if c == '"':
        erros.append(ErroFonte(linha, col, 'this text never ends', 'close it with " on the same line'))
        return fim_linha
    if c.isdigit():
        cru = re.match(r'[\w.]+', fonte[i:]).group()
        erros.append(ErroFonte(linha, col, f'"{cru}" is not a number', 'write numbers like 3, 0.5 or 1.0f'))
        return i + len(cru)
    dica = {"'": 'texts use double quotes', '&': 'write && for "and"', '|': 'write || for "or"', '#': 'comments start with //',
            '.': 'write a decimal like 0.5'}.get(c, '')
    erros.append(ErroFonte(linha, col, f'"{c}" is not part of the language', dica))
    if c == "'":                                                        # pula o texto todo, senao cada palavra vira erro
        fecha = fonte.find("'", i + 1, fim_linha)
        return fecha + 1 if fecha > 0 else fim_linha
    return i + 1


def _sem_escapes(cru, linha, col, erros):
    def troca(m):
        if m.group(1) not in _ESCAPES:
            erros.append(ErroFonte(linha, col + m.start(), f'"{m.group()}" means nothing inside a text', r'use \" \\ \n or \t'))
        return _ESCAPES.get(m.group(1), '')
    return re.sub(r'\\(.)', troca, cru)[1:-1]


# ---------------------------------------------------------------- arvore

class No:
    """Um no da arvore. tipo diz quais campos existem; t (tipo do valor) e conv (int que vira float) saem da conferencia."""

    def __init__(self, tipo, onde, **campos):
        self.tipo, self.linha, self.coluna = tipo, onde.linha, onde.coluna
        self.t, self.conv = None, False
        self.__dict__.update(campos)


NIVEL = {'||': 1, '&&': 2, '==': 3, '!=': 3, '<': 4, '<=': 4, '>': 4, '>=': 4, '+': 5, '-': 5, '*': 6, '/': 6, '%': 6}
_ATRIBUI = ('=', '+=', '-=', '*=', '/=')


class _Leitor:
    """Pedacos -> {'globais': [no], 'funcoes': [no]}. Um erro nao para a leitura: pula para o proximo comando e segue."""

    def __init__(self, pedacos):
        self.pedacos, self.i = pedacos, 0
        self.erros = []
        self.quebrou = False                                            # ficou trecho sem ler: nao adianta conferir os tipos

    # ---- andar pelos pedacos
    @property
    def atual(self):
        return self.pedacos[self.i]

    def olha(self, n=1):
        return self.pedacos[min(self.i + n, len(self.pedacos) - 1)]

    def anda(self):
        p = self.atual
        if p.tipo != 'fim':
            self.i += 1
        return p

    def ve(self, *valores):
        return self.atual.tipo in ('sinal', 'reservada') and self.atual.valor in valores

    def aceita(self, valor):
        return self.anda() if self.ve(valor) else None

    def espera(self, valor, dica=''):
        if self.ve(valor):
            return self.anda()
        self.falha(f"expected '{valor}' but found {self.mostra()}", dica)

    def mostra(self):
        p = self.atual
        return 'the end of the program' if p.tipo == 'fim' else f'the text {p.cru}' if p.tipo == 'texto' else f"'{p.cru}'"

    def falha(self, msg, dica='', onde=None):
        onde = onde or self.atual
        raise ErroFonte(onde.linha, onde.coluna, msg, dica)

    def ponto_virgula(self):
        """o ';' que falta no fim da linha e anotado no lugar certo e a leitura segue como se ele estivesse la"""
        if self.aceita(';'):
            return
        antes = self.pedacos[self.i - 1]
        e = ErroFonte(antes.linha, antes.coluna + len(antes.cru), f"expected ';' but found {self.mostra()}", "add ';'")
        if self.atual.linha == antes.linha and not self.ve('}'):
            raise e
        self.erros.append(e)

    def recupera(self, e, inicio):
        """anota o erro e pula ate o fim do comando (ou do bloco dele)"""
        self.erros.append(e)
        self.quebrou = True
        if self.i == inicio and not self.ve('}'):
            self.anda()
        fundo = sum((p.valor == '{') - (p.valor == '}') for p in self.pedacos[inicio:self.i] if p.tipo == 'sinal')      # chaves ja abertas
        while self.atual.tipo != 'fim':
            nova = self.atual.linha > self.pedacos[self.i - 1].linha
            if fundo == 0 and (self.ve('}') or nova and self.atual.tipo == 'reservada' and self.atual.valor != 'else'):
                return
            v = self.anda()
            if v.tipo != 'sinal':
                continue
            fundo += (v.valor == '{') - (v.valor == '}')
            if fundo == 0 and (v.valor == ';' or v.valor == '}' and not self.ve(';', ',', ')', 'else')):
                return

    # ---- topo
    def programa(self):
        prog = {'globais': [], 'funcoes': []}
        while self.atual.tipo != 'fim':
            inicio = self.i
            try:
                no = self.topo()
                prog['funcoes' if no.tipo == 'funcao' else 'globais'].append(no)
            except ErroFonte as e:
                self.recupera(e, inicio)
                self.aceita('}')
        return prog

    def topo(self):
        if self.ve('}'):
            self.falha("this '}' closes nothing", 'remove it')
        if not self.comeca_declaracao():
            self.falha(f'expected a variable or a function but found {self.mostra()}', 'commands go inside a function, like void Main() { ... }')
        const = self.aceita('const')
        tipo = self.le_tipo(com_void=True)
        nome = self.le_nome('function' if tipo.valor == 'void' else 'variable or function')
        if not self.ve('('):
            return self.resto_variavel(tipo, nome, bool(const))
        if const:
            self.falha('a function cannot be const', "remove 'const'", const)
        params = self.lista(')', self.parametro)
        if not self.ve('{'):
            self.falha(f"expected '{{' but found {self.mostra()}", 'write the body here; functions can be called before they are written')
        return No('funcao', nome, nome=nome.valor, retorno=tipo.valor, params=params, corpo=self.bloco())

    def comeca_declaracao(self):
        """tipo ou const; dois nomes seguidos sao uma declaracao com o tipo escrito errado"""
        return self.ve('const', 'void', *TIPOS) or self.atual.tipo == 'nome' and self.olha().tipo == 'nome'

    def le_tipo(self, com_void=False):
        p = self.atual
        if self.ve(*TIPOS) or com_void and self.ve('void'):
            return self.anda()
        if self.ve('void'):
            self.falha('void is only for functions that give back nothing')
        if p.tipo == 'nome':
            certo = DE_OUTRAS.get(p.valor.lower()) or _parecido(p.valor, TIPOS + ('void',))
            self.falha(f"there is no type called '{p.valor}'", f"did you mean '{certo}'?" if certo else 'types: ' + ', '.join(TIPOS))
        self.falha(f'expected a type but found {self.mostra()}', 'types: ' + ', '.join(TIPOS))

    def le_nome(self, oque):
        if self.atual.tipo == 'nome':
            return self.anda()
        self.falha(f'expected the name of the {oque} but found {self.mostra()}',
                   f"'{self.atual.valor}' is a word of the language, pick another name" if self.atual.tipo == 'reservada' else '')

    def parametro(self):
        const = self.aceita('const')
        tipo = self.le_tipo()
        nome = self.le_nome('parameter')
        return No('param', nome, nome=nome.valor, de=tipo.valor, const=bool(const))

    def resto_variavel(self, tipo, nome, const):
        """depois de `Tipo nome`: o valor inicial e o ';'"""
        if tipo.valor == 'void':
            self.falha('a variable cannot be void', 'void is only for functions that give back nothing', tipo)
        if self.ve('('):
            self.falha(f"expected '=' but found {self.mostra()}", 'functions cannot be written inside another function')
        if not self.ve('='):
            self.falha(f"'{nome.valor}' needs a first value", f'write {tipo.valor} {nome.valor} = ...;', nome)
        self.anda()
        no = No('declara', nome, nome=nome.valor, de=tipo.valor, const=const, valor=self.expressao())
        self.ponto_virgula()
        return no

    def lista(self, fecha, item):
        """itens separados por virgula, do sinal que abre ate o que fecha"""
        abre, itens = self.anda(), []
        while not self.ve(fecha):
            itens.append(item())
            if self.aceita(','):
                if fecha == ')' and self.ve(')'):
                    self.falha("expected a value after ',' but found ')'", "remove the ','")
            elif not self.ve(fecha):
                self.falha(f"expected ',' or '{fecha}' but found {self.mostra()}", f"the '{abre.valor}' is on line {abre.linha}")
        self.anda()
        return itens

    # ---- comandos
    def bloco(self):
        abre, saida = self.espera('{'), []
        while not self.ve('}'):
            if self.atual.tipo == 'fim':
                self.quebrou = True
                self.falha("this '{' is never closed", "add '}'", abre)
            inicio = self.i
            try:
                no = self.comando()
                if no:
                    saida.append(no)
            except ErroFonte as e:
                if self.atual.tipo == 'fim':
                    raise
                self.recupera(e, inicio)
        self.anda()
        return saida

    def corpo(self):
        """bloco, ou um comando so sem chaves"""
        if self.ve('{'):
            return self.bloco()
        no = self.comando()
        return [no] if no else []

    def comando(self):
        p = self.atual
        if self.aceita(';'):
            return None
        if self.ve('{'):
            return No('bloco', p, corpo=self.bloco())
        if self.ve('if'):
            return self.se()
        if self.ve('for'):
            return self.para()
        if self.aceita('while'):
            self.espera('(')
            cond = self.expressao()
            self.fecha_condicao()
            return No('enquanto', p, cond=cond, corpo=self.corpo())
        if self.aceita('return'):
            valor = None if self.ve(';', '}') else self.expressao()
            self.ponto_virgula()
            return No('devolve', p, valor=valor)
        if self.ve('else'):
            self.falha("this 'else' has no 'if' before it", "'else' comes right after the body of an 'if'")
        no = self.declaracao() if self.comeca_declaracao() else None
        if no is None:
            no = self.simples()
            self.ponto_virgula()
        return no

    def declaracao(self):
        const = self.aceita('const')
        tipo = self.le_tipo(com_void=True)
        return self.resto_variavel(tipo, self.le_nome('variable'), bool(const))

    def fecha_condicao(self):
        self.espera(')', "use '==' to compare" if self.ve('=') else '')

    def se(self):
        p = self.anda()
        self.espera('(')
        cond = self.expressao()
        self.fecha_condicao()
        entao = self.corpo()
        senao = self.corpo() if self.aceita('else') else None
        return No('se', p, cond=cond, entao=entao, senao=senao, uso=False)

    def para(self):
        p = self.anda()
        self.espera('(')
        k = 1 if self.ve('const') else 0
        if self.olha(k + 2).valor == ':' and self.olha(k + 2).tipo == 'sinal':
            var = self.parametro()
            self.anda()
            lista = self.expressao()
            self.espera(')')
            return No('cada', p, var=var, lista=lista, corpo=self.corpo())
        inicio = cond = passo = None
        if self.comeca_declaracao():
            inicio = self.declaracao()
        elif not self.aceita(';'):
            inicio = self.simples()
            self.espera(';', 'write for (start; condition; step)')
        if not self.ve(';'):
            cond = self.expressao()
        self.espera(';', 'write for (start; condition; step)')
        if not self.ve(')'):
            passo = self.simples()
        self.espera(')')
        return No('para', p, inicio=inicio, cond=cond, passo=passo, corpo=self.corpo())

    def simples(self):
        """atribuicao, ++/-- ou chamada. a += b vira a = a + b ja aqui."""
        if self.ve('++', '--'):
            self.falha(f"'{self.atual.valor}' goes after the name", f'write i{self.atual.valor}')
        p = self.atual
        no = self.expressao()
        op = self.atual
        if self.ve(*_ATRIBUI, '++', '--'):
            self.anda()
            if no.tipo != 'nome':
                self.falha('only a variable can receive a value', onde=p)
            if op.valor == '=':
                return No('atribui', p, nome=no.nome, valor=self.expressao(), conta=None)
            valor = No('int', op, valor=1) if op.valor in ('++', '--') else self.expressao()
            return No('atribui', p, nome=no.nome, valor=No('conta', op, op=op.valor[0], a=no, b=valor), conta=op.valor)
        if no.tipo != 'chamada':
            if no.tipo == 'nome' and no.nome in ('break', 'continue'):
                self.falha(f"the language has no '{no.nome}'", 'use the condition of the loop, or return', p)
            self.falha('this line does nothing', 'call a function or give a value to a variable', p)
        return No('chama', p, chamada=no)

    # ---- expressoes
    def expressao(self, minimo=1):
        a = self.unario()
        while self.atual.tipo == 'sinal' and NIVEL.get(self.atual.valor, 0) >= minimo:
            op = self.anda()
            a = No('conta', op, op=op.valor, a=a, b=self.expressao(NIVEL[op.valor] + 1))
        return a

    def unario(self):
        if self.ve('-', '!'):
            op = self.anda()
            return No('sinal', op, op=op.valor, a=self.unario())
        no = self.primario()
        while self.ve('['):
            p = self.anda()
            no = No('indice', p, a=no, i=self.expressao())
            self.espera(']')
        return no

    def primario(self):
        p = self.atual
        if p.tipo in ('int', 'float', 'texto'):
            self.anda()
            return No(p.tipo, p, valor=p.valor)
        if self.ve('true', 'false'):
            return No('bool', self.anda(), valor=p.valor == 'true')
        if p.tipo == 'nome':
            self.anda()
            return No('chamada', p, nome=p.valor, args=self.lista(')', self.expressao)) if self.ve('(') else No('nome', p, nome=p.valor)
        if self.aceita('('):
            no = self.expressao()
            self.espera(')')
            return no
        if self.ve('{'):
            return No('chaves', p, itens=self.lista('}', self.expressao))
        self.falha(f'expected a value but found {self.mostra()}')


# ---------------------------------------------------------------- funcoes embutidas

# nome: (retorno, [(tipo, nome)], quantos sao obrigatorios). Print aceita qualquer coisa e e tratado a parte.
EMBUTIDAS = {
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


# ---------------------------------------------------------------- conferencia dos tipos

NUMEROS = ('int', 'Layer', 'float')
ITEM = {'Samples': 'Text', 'Table': 'Row', 'Row': 'Text'}
SO_STARTWITH = 'an if decided while the model is in use can only guard one StartWith("word") for now'


def _tipo_conta(op, a, b):
    """tipo do resultado de `a op b`, ou None se a conta nao existe"""
    numeros = a in NUMEROS and b in NUMEROS
    if op in ('&&', '||'):
        return a if a == b and a in ('bool', 'Condition') else None
    if op in ('==', '!='):
        return 'bool' if numeros or a == b and a in ('Text', 'bool') else None
    if op in ('<', '<=', '>', '>='):
        return 'bool' if numeros else None
    if numeros:
        if 'float' in (a, b):
            return None if op == '%' else 'float'
        return 'int'
    if op == '+' and 'Text' in (a, b) and all(x == 'Text' or x in NUMEROS for x in (a, b)):
        return 'Text'
    if op in ('+', '-') and a == b == 'Concept' or op in ('*', '/') and a == 'Concept' and b in NUMEROS \
            or op == '*' and a in NUMEROS and b == 'Concept':
        return 'Concept'
    return None


def _dica_conta(op, a, b):
    if {a, b} == {'bool', 'Condition'}:
        return 'a Condition is decided while the model is in use, a bool while compiling'
    if op == '%':
        return '% works on whole numbers'
    if 'Concept' in (a, b):
        return 'concepts can be added, subtracted and multiplied or divided by a number'
    if op in ('&&', '||'):
        return 'both sides must be bool, or both Condition'
    return ''


def _dica_troca(veio, quer):
    """dica para um valor do tipo `veio` onde se esperava `quer`"""
    if quer == 'Concept' and veio == 'Text':
        return 'write Region("...")'
    if quer in ('int', 'Layer') and veio == 'float':
        return f'{quer} is a whole number'
    if quer == 'float' and veio == 'Layer':
        return 'multiply it by 1.0f'
    if quer == 'Text' and veio in NUMEROS:
        return 'write "" + the number'
    if quer == 'Condition' and veio == 'Situation':
        return 'write In(...)'
    if quer in ('Situation', 'Samples') and veio == 'Text':
        return 'write { "..." }'
    return ''


def _sempre_devolve(corpo):
    """todo caminho do corpo passa por um return?"""
    for no in corpo:
        if no.tipo == 'devolve':
            return True
        if no.tipo == 'bloco' and _sempre_devolve(no.corpo):
            return True
        if no.tipo == 'se' and no.senao is not None and _sempre_devolve(no.entao) and _sempre_devolve(no.senao):
            return True
        if no.tipo in ('enquanto', 'para') and (no.cond is None or no.cond.tipo == 'bool' and no.cond.valor):
            return True                                                 # laco sem fim: so sai por return
    return False


class _Conferencia:
    """Confere tudo antes de executar, inclusive o que nunca vai rodar. Anota em cada no o tipo do valor (t), o int que vira
    float (conv) e os `if` decididos em uso (uso). Um tipo None quer dizer "ja deu erro aqui": nao gera outro por cima."""

    def __init__(self, prog):
        self.prog, self.erros = prog, []
        self.funcoes = {}
        self.escopos = [{}]                                             # nome -> (tipo, const)
        self.retorno = None
        self.duvida = False                                             # dentro de um if com a condicao errada: StartWith pode estar certo

    def erro(self, onde, msg, dica=''):
        self.erros.append(ErroFonte(onde.linha, onde.coluna, msg, dica))

    def tudo(self):
        for f in self.prog['funcoes']:
            if f.nome in EMBUTIDAS:
                self.erro(f, f"'{f.nome}' already exists in the language", 'pick another name')
            elif f.nome in self.funcoes:
                self.erro(f, f"there is already a function '{f.nome}' on line {self.funcoes[f.nome].linha}", 'pick another name')
            else:
                self.funcoes[f.nome] = f
        for g in self.prog['globais']:
            if g.nome in EMBUTIDAS or g.nome in self.funcoes:
                self.erro(g, f"'{g.nome}' is already the name of a function", 'pick another name')
            self.c_declara(g)
        for f in self.prog['funcoes']:
            self.funcao(f)
        self.confere_main()

    def confere_main(self):
        f = self.funcoes.get('Main')
        if f is None:
            perto = next((x for x in self.prog['funcoes'] if x.nome.lower() == 'main'), None)
            if perto:
                self.erro(perto, "the program has no 'Main' function", f"rename '{perto.nome}' to 'Main'")
            else:
                self.erros.append(ErroFonte(1, 1, "the program has no 'Main' function", 'add void Main() { ... }'))
        elif f.retorno != 'void' or f.params:
            self.erro(f, 'Main takes no values and gives back nothing', 'write void Main()')

    def funcao(self, f):
        self.retorno = f.retorno
        self.escopos.append({})
        for p in f.params:
            self.declara(p, p.nome, p.de, p.const)
        self.comandos(f.corpo)
        self.escopos.pop()
        if f.retorno != 'void' and not _sempre_devolve(f.corpo):
            self.erro(f, f"'{f.nome}' can end without giving back a {f.retorno}", "add 'return ...;' at the end")

    # ---- nomes
    def declara(self, onde, nome, tipo, const):
        if nome in self.escopos[-1]:
            self.erro(onde, f"'{nome}' already exists here", 'pick another name, or drop the type to change its value')
        else:
            self.escopos[-1][nome] = (tipo, const)

    def variavel(self, no):
        for e in reversed(self.escopos):
            if no.nome in e:
                return e[no.nome]
        if no.nome in self.funcoes or no.nome in EMBUTIDAS:
            self.erro(no, f"'{no.nome}' is a function", f'call it: {no.nome}(...)')
        else:
            perto = _parecido(no.nome, [n for e in self.escopos for n in e])
            self.erro(no, f"'{no.nome}' does not exist here", f"did you mean '{perto}'?" if perto else 'declare it first')
        return None, False

    # ---- comandos
    def comandos(self, corpo):
        for no in corpo:
            getattr(self, 'c_' + no.tipo)(no)

    def dentro(self, corpo):
        self.escopos.append({})
        self.comandos(corpo)
        self.escopos.pop()

    def c_bloco(self, no):
        self.dentro(no.corpo)

    def c_declara(self, no):
        self.encaixa(no.valor, no.de, f"'{no.nome}'", chaves=True)
        self.declara(no, no.nome, no.de, no.const)

    def c_atribui(self, no):
        tipo, const = self.variavel(no)
        if tipo is None:
            return
        if const:
            self.erro(no, f"'{no.nome}' is const and cannot change", "remove 'const' from its declaration")
        elif no.conta in ('++', '--') and tipo not in NUMEROS:
            self.erro(no, f"'{no.conta}' works on numbers, and '{no.nome}' is {tipo}")
            return
        self.encaixa(no.valor, tipo, f"'{no.nome}'")

    def c_chama(self, no):
        self.chamada(no.chamada)

    def c_devolve(self, no):
        if self.retorno == 'void':
            if no.valor:
                self.erro(no, 'a void function gives back nothing', "write only 'return;'")
        elif no.valor is None:
            self.erro(no, f'expected a {self.retorno} after return')
        else:
            self.encaixa(no.valor, self.retorno, 'return')

    def c_se(self, no):
        t = self.tipo(no.cond)
        if t == 'Condition':
            no.uso = True
            self.so_startwith(no, no.entao)
            if no.senao is not None:
                self.so_startwith(no, no.senao)
            return
        if t not in (None, 'bool'):
            self.erro(no.cond, f"'if' expected a bool or a Condition but found {t}", self.dica_condicao(t))
        antes, self.duvida = self.duvida, self.duvida or t != 'bool'
        self.dentro(no.entao)
        self.dentro(no.senao or [])
        self.duvida = antes

    @staticmethod
    def dica_condicao(t):
        return 'write In(...)' if t == 'Situation' else 'compare it, like x > 0' if t in NUMEROS else ''

    def so_startwith(self, no, corpo):
        unico = len(corpo) == 1 and corpo[0].tipo == 'chama' and corpo[0].chamada.nome == 'StartWith'
        if unico:
            self.argumentos(corpo[0].chamada)
            return
        fora = [c for c in corpo if not (c.tipo == 'chama' and c.chamada.nome == 'StartWith')]
        self.erro(fora[0] if fora else corpo[1] if corpo else no, SO_STARTWITH, 'move the rest out of the if')

    def condicao_laco(self, cond, laco):
        t = self.tipo(cond)
        if t == 'Condition':
            self.erro(cond, f"'{laco}' cannot use a Condition", 'a Condition is decided while the model is in use: use it in an if')
        elif t not in (None, 'bool'):
            self.erro(cond, f"'{laco}' expected a bool but found {t}", self.dica_condicao(t))

    def c_enquanto(self, no):
        self.condicao_laco(no.cond, 'while')
        self.dentro(no.corpo)

    def c_para(self, no):
        self.escopos.append({})
        if no.inicio:
            self.comandos([no.inicio])
        if no.cond:
            self.condicao_laco(no.cond, 'for')
        if no.passo:
            self.comandos([no.passo])
        self.dentro(no.corpo)
        self.escopos.pop()

    def c_cada(self, no):
        t = self.tipo(no.lista)
        if t not in (None, 'Samples', 'Table'):
            self.erro(no.lista, f"'for' can only walk through Samples or a Table, not {t}")
        elif t and no.var.de != ITEM[t]:
            self.erro(no.var, f'each item of a {t} is a {ITEM[t]}, not {no.var.de}', f'write {ITEM[t]} {no.var.nome}')
        self.escopos.append({no.var.nome: (no.var.de, no.var.const)})
        self.dentro(no.corpo)
        self.escopos.pop()

    # ---- expressoes
    def encaixa(self, no, quer, onde, chaves=False):
        """confere que a expressao cabe onde se espera `quer` e anota a conversao. chaves: aqui pode vir { ... }"""
        if no.tipo == 'chaves' and chaves:
            self.chaves(no, quer)
            return
        t = self.tipo(no)
        if t is None or t == quer or {t, quer} == {'int', 'Layer'}:
            return
        if (t, quer) == ('int', 'float'):
            no.conv = True
            return
        self.erro(no, f'{onde} expected {quer} but found {t}', _dica_troca(t, quer))

    def chaves(self, no, quer):
        no.t = quer
        itens = no.itens
        if quer == 'Situation':
            if len(itens) not in (1, 2):
                self.erro(no, f'a Situation takes 1 or 2 texts, not {len(itens)}', 'write { "phrase inside", "phrase outside" }')
        elif quer == 'Samples':
            if not itens:
                self.erro(no, 'Samples needs at least one text')
        elif quer == 'Table':
            self.linhas_tabela(no)
            return
        else:
            self.erro(no, f'{quer} cannot be written with {{ }}', '{ } makes a Situation, Samples or a Table')
            return
        for x in itens:
            self.encaixa(x, 'Text', quer)

    def linhas_tabela(self, no):
        if not no.itens:
            self.erro(no, 'a Table needs at least one row')
        largura = None
        for x in no.itens:
            if x.tipo != 'chaves':
                self.erro(x, 'each row of a Table goes inside { }', 'write { { "a", "b" }, { "c", "d" } }')
                continue
            x.t = 'Row'
            largura = len(x.itens) if largura is None else largura
            if not x.itens:
                self.erro(x, 'this row is empty')
            elif len(x.itens) != largura:
                self.erro(x, f'this row has {len(x.itens)} texts and the first one has {largura}', 'all rows have the same size')
            for y in x.itens:
                self.encaixa(y, 'Text', 'Table')

    def tipo(self, no):
        no.t = getattr(self, 't_' + no.tipo)(no)
        return no.t

    def t_int(self, no):
        return 'int'

    def t_float(self, no):
        return 'float'

    def t_bool(self, no):
        return 'bool'

    def t_texto(self, no):
        return 'Text'

    def t_nome(self, no):
        return self.variavel(no)[0]

    def t_chaves(self, no):
        self.erro(no, '{ } only works in a declaration or as a value of a call', 'declare a variable with it first')

    def t_sinal(self, no):
        t = self.tipo(no.a)
        if t is None:
            return None
        if no.op == '!' and t in ('bool', 'Condition') or no.op == '-' and t in ('float', 'Concept'):
            return t
        if no.op == '-' and t in NUMEROS:
            return 'int'
        self.erro(no, f"'{no.op}' does not work on {t}", 'write !In(...)' if (no.op, t) == ('!', 'Situation') else '')

    def t_indice(self, no):
        t, i = self.tipo(no.a), self.tipo(no.i)
        if i not in (None, 'int', 'Layer'):
            self.erro(no.i, f'the position inside [ ] expected int but found {i}')
        if t is None or t in ITEM:
            return ITEM.get(t)
        self.erro(no, f'[ ] does not work on {t}', 'it works on Row, Samples and Table')

    def t_conta(self, no):
        a, b = self.tipo(no.a), self.tipo(no.b)
        if a is None or b is None:
            return None
        t = _tipo_conta(no.op, a, b)
        if t is None:
            self.erro(no, f"'{no.op}' does not work between {a} and {b}", _dica_conta(no.op, a, b))
        return t

    def t_chamada(self, no):
        t = self.chamada(no)
        if t == 'void':
            self.erro(no, f"'{no.nome}' gives back nothing, so it cannot be used as a value")
            return None
        return t

    def chamada(self, no):
        if no.nome == 'StartWith' and not self.duvida:
            self.erro(no, 'StartWith only works inside an if over a Condition', 'write if (In(situation)) { StartWith("word"); }')
        return self.argumentos(no)

    def argumentos(self, no):
        """confere nome, quantidade e tipos de uma chamada; devolve o tipo do resultado"""
        if no.nome == 'Print':
            for a in no.args:
                self.tipo(a)
            return 'void'
        if no.nome in EMBUTIDAS:
            retorno, params, minimo = EMBUTIDAS[no.nome]
        elif no.nome in self.funcoes:
            f = self.funcoes[no.nome]
            retorno, params, minimo = f.retorno, [(p.de, p.nome) for p in f.params], len(f.params)
        else:
            perto = _parecido(no.nome, list(EMBUTIDAS) + list(self.funcoes))
            self.erro(no, f"there is no function called '{no.nome}'", f"did you mean '{perto}'?" if perto else '')
            for a in no.args:
                if a.tipo != 'chaves':
                    self.tipo(a)
            return None
        if not minimo <= len(no.args) <= len(params):
            quantos = f'{minimo}' if minimo == len(params) else f'{minimo} or {len(params)}'
            self.erro(no, f"'{no.nome}' takes {quantos} value{'' if quantos == '1' else 's'} but got {len(no.args)}",
                      f'{no.nome}({", ".join(f"{t} {n}" for t, n in params)})')
        for a, (t, n) in zip(no.args, params):
            self.encaixa(a, t, f"'{n}' of {no.nome}", chaves=True)
        return retorno


# ---------------------------------------------------------------- condicao de uso

# arvore: ('in', nome mostrado, (dentro, fora), amostras) | ('!', x) | ('&&', a, b) | ('||', a, b)

def _folhas(c):
    return [c] if c[0] == 'in' else [f for x in c[1:] for f in _folhas(x)]


def _vale(c, v):
    if c[0] == 'in':
        return v[c[2]]
    if c[0] == '!':
        return not _vale(c[1], v)
    if c[0] == '&&':
        return _vale(c[1], v) and _vale(c[2], v)
    return _vale(c[1], v) or _vale(c[2], v)


def _escreve_condicao(c):
    if c[0] == 'in':
        return f'In({c[1]})'
    if c[0] == '!':
        x = _escreve_condicao(c[1])
        return f'!({x})' if c[1][0] in ('&&', '||') else '!' + x
    return f' {c[0]} '.join(f'({_escreve_condicao(x)})' if (c[0], x[0]) == ('&&', '||') else _escreve_condicao(x) for x in c[1:])


# ---------------------------------------------------------------- valores

def _soma(a, b, k=1.0):
    """a + k*b entre conceitos {regiao: coeficiente}; o que zera some"""
    saida = dict(a)
    for r, c in b.items():
        saida[r] = saida.get(r, 0.0) + k * c
    return {r: c for r, c in saida.items() if abs(c) > 1e-12}


def _escreve_conceito(c):
    s = ''
    for r, k in c.items():
        s += (' - ' if k < 0 else ' + ') if s else ('-' if k < 0 else '')
        s += f'{abs(k):g}*{r}'
    return s or '0'


def _escreve(v, t):
    """um valor do tipo t como texto, para Print e para juntar textos"""
    if t == 'Text':
        return v
    if t == 'bool':
        return 'true' if v else 'false'
    if t == 'Concept':
        return _escreve_conceito(v)
    if t == 'Condition':
        return _escreve_condicao(v)
    if t == 'Table':
        return '{ ' + ', '.join(_escreve(x, 'Row') for x in v) + ' }'
    if t in ('Situation', 'Samples', 'Row'):
        return '{ ' + ', '.join(f'"{x}"' for x in v) + ' }'
    return repr(v)


_COMPARA = {'==': lambda a, b: a == b, '!=': lambda a, b: a != b, '<': lambda a, b: a < b, '<=': lambda a, b: a <= b,
            '>': lambda a, b: a > b, '>=': lambda a, b: a >= b}


# ---------------------------------------------------------------- execucao

class _Execucao:
    """Roda o programa ja conferido e junta o plano. Comando devolve None, ou (valor,) quando passou por um return.
    Valores: Concept = dict, Situation = (dentro, fora), Samples/Row/Table = tuplas, Condition = arvore."""

    def __init__(self, prog, contexto):
        contexto = contexto or {}
        self.prog = prog
        self.funcoes = {f.nome: f for f in prog['funcoes']}
        self.regioes = contexto.get('regions')
        self.n_camadas = int(contexto.get('layers') or CAMADAS)
        self.globais = {}
        self.escopos = [self.globais]
        self.passos = self.fundo = 0
        self.nomes, self.respostas = {}, {}                             # nome de regra -> quantas; pergunta -> linha
        self.plano = {'camadas': [], 'regras': [], 'proteja': [], 'espere': [], 'taxas': [], 'avisos': []}

    @staticmethod
    def falha(onde, msg, dica=''):
        raise ErroFonte(onde.linha, onde.coluna, msg, dica)

    def roda(self):
        for g in self.prog['globais']:
            self.c_declara(g)
        principal = self.funcoes['Main']
        self.chama(principal, [], principal)
        for pergunta, onde in self.plano['proteja']:
            if pergunta in self.respostas:
                self.falha(onde, 'this question is protected but also has an Answer',
                           f'the Answer is on line {self.respostas[pergunta]}: keep only one of them')
        self.plano['proteja'] = [(p, onde.linha) for p, onde in self.plano['proteja']]
        if not self.plano['camadas'] and not self.plano['regras']:
            self.falha(principal, 'the program does nothing', 'use Remove, Reinforce, Answer or an if with StartWith')
        return self.plano

    def passo(self, onde):
        self.passos += 1
        if self.passos > MAX_PASSOS:
            self.falha(onde, f'the program ran more than {MAX_PASSOS} steps', 'is there a loop that never ends?')

    def chama(self, f, valores, onde):
        self.passo(onde)
        if self.fundo > MAX_FUNDO:                                      # Main e o fundo 0
            self.falha(onde, f"'{f.nome}' was called more than {MAX_FUNDO} levels deep", 'is there a function that never stops calling itself?')
        antes, self.escopos = self.escopos, [self.globais, {p.nome: v for p, v in zip(f.params, valores)}]
        self.fundo += 1
        r = self.comandos(f.corpo)
        self.fundo -= 1
        self.escopos = antes
        return r[0] if r else None

    # ---- comandos
    def comandos(self, corpo):
        for no in corpo:
            r = getattr(self, 'c_' + no.tipo)(no)
            if r:
                return r
        return None

    def dentro(self, corpo):
        self.escopos.append({})
        r = self.comandos(corpo)
        self.escopos.pop()
        return r

    def c_bloco(self, no):
        return self.dentro(no.corpo)

    def c_declara(self, no):
        self.escopos[-1][no.nome] = self.valor(no.valor)

    def c_atribui(self, no):
        v = self.valor(no.valor)
        self.escopo_de(no)[no.nome] = v

    def escopo_de(self, no):
        for e in reversed(self.escopos):
            if no.nome in e:
                return e
        self.falha(no, f"'{no.nome}' is used before it gets its first value", 'move its declaration up')

    def c_chama(self, no):
        self.v_chamada(no.chamada)

    def c_devolve(self, no):
        return (self.valor(no.valor) if no.valor else None,)

    def c_se(self, no):
        cond = self.valor(no.cond)
        if no.uso:
            return self.regra_se(no, cond)
        return self.dentro(no.entao if cond else no.senao or [])

    def c_enquanto(self, no):
        while self.valor(no.cond):
            self.passo(no)
            r = self.dentro(no.corpo)
            if r:
                return r
        return None

    def c_para(self, no):
        self.escopos.append({})
        r = None
        if no.inicio:
            self.comandos([no.inicio])
        while not r and (no.cond is None or self.valor(no.cond)):
            self.passo(no)
            r = self.dentro(no.corpo)
            if no.passo and not r:
                self.comandos([no.passo])
        self.escopos.pop()
        return r

    def c_cada(self, no):
        for item in self.valor(no.lista):
            self.passo(no)
            self.escopos.append({no.var.nome: item})
            r = self.dentro(no.corpo)
            self.escopos.pop()
            if r:
                return r
        return None

    # ---- expressoes
    def valor(self, no):
        v = getattr(self, 'v_' + no.tipo)(no)
        return float(v) if no.conv else v

    def literal(self, no):
        return no.valor

    v_int = v_float = v_bool = v_texto = literal

    def v_nome(self, no):
        return self.escopo_de(no)[no.nome]

    def v_chaves(self, no):
        itens = tuple(self.valor(x) for x in no.itens)
        if no.t == 'Situation':
            dentro, fora = itens if len(itens) == 2 else (itens[0], '')
            if not dentro.strip():
                self.falha(no, 'the first phrase of a Situation cannot be empty', 'it is the phrase that puts a question inside the situation')
            if dentro == fora:
                self.falha(no, 'the two phrases of this Situation are the same', 'the second one is for questions outside the situation')
            return dentro, fora
        if no.t == 'Samples':
            for x, v in zip(no.itens, itens):
                if not v.strip():
                    self.falha(x, 'a text of Samples cannot be empty')
        return itens

    def v_sinal(self, no):
        a = self.valor(no.a)
        if no.op == '!':
            return ('!', a) if no.t == 'Condition' else not a
        return _soma({}, a, -1.0) if no.t == 'Concept' else -a

    def v_indice(self, no):
        lista, i = self.valor(no.a), self.valor(no.i)
        if not 0 <= i < len(lista):
            self.falha(no.i, f'position {i} does not exist in this {no.a.t}', f'it goes from 0 to {len(lista) - 1}')
        return lista[i]

    def v_conta(self, no):
        op = no.op
        a = self.valor(no.a)
        if op in ('&&', '||'):
            if no.t == 'Condition':
                return op, a, self.valor(no.b)
            return self.valor(no.b) if a == (op == '&&') else a
        b = self.valor(no.b)
        if op in _COMPARA:
            return _COMPARA[op](a, b)
        if op in ('/', '%') and b == 0:
            self.falha(no, 'division by zero')
        if no.t == 'Text':
            s = _escreve(a, no.a.t) + _escreve(b, no.b.t)
            if len(s) > MAX_TEXTO:
                self.falha(no, f'this text grew past {MAX_TEXTO} letters')
            return s
        if no.t == 'Concept':
            return self.conta_conceito(no, a, b)
        return self.cabe(no, self.conta_numero(op, a, b, no.t))

    def conta_conceito(self, no, a, b):
        if no.op in ('+', '-'):
            r = _soma(a, b, 1.0 if no.op == '+' else -1.0)
        elif no.op == '/':
            r = _soma({}, {k: c / b for k, c in a.items()})
        else:
            r = _soma({}, a, b) if isinstance(a, dict) else _soma({}, b, a)
        for c in r.values():
            self.cabe(no, c)
        return r

    @staticmethod
    def conta_numero(op, a, b, t):
        if op == '+':
            return a + b
        if op == '-':
            return a - b
        if op == '*':
            return a * b
        if op == '/' and t == 'float':
            return a / b
        q = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)        # como em C: corta para o lado do zero
        return q if op == '/' else a - q * b

    def cabe(self, no, v):
        if abs(v) >= 2 ** 63 if isinstance(v, int) else not math.isfinite(v):
            self.falha(no, 'this number got too big')
        return v

    def v_chamada(self, no):
        valores = [self.valor(a) for a in no.args]
        if no.nome in EMBUTIDAS:
            return getattr(self, 'f_' + no.nome)(no, *valores)
        return self.chama(self.funcoes[no.nome], valores, no)

    # ---- funcoes embutidas
    def cheio(self, no, i, texto, oque):
        """texto do argumento i sem espaco nas pontas; vazio e erro"""
        if not texto.strip():
            self.falha(no.args[i], f'the {oque} of {no.nome} cannot be empty')
        return texto.strip()

    def f_Region(self, no, regiao):
        self.cheio(no, 0, regiao, 'id')
        if self.regioes is not None and regiao not in self.regioes:
            perto = difflib.get_close_matches(regiao, self.regioes, 3, 0.5)
            resto = len(self.regioes) - 12
            dica = 'did you mean ' + ' or '.join(f'"{p}"' for p in perto) + '?' if perto else \
                'measured: ' + ', '.join(self.regioes[:12]) + (f' and {resto} more' if resto > 0 else '') if self.regioes else \
                'no region was measured yet'
            self.falha(no.args[0], f'there is no region "{regiao}"', dica)
        return {regiao: 1.0}

    def f_Layers(self, no):
        return self.n_camadas

    def camada(self, no, l, conceito, forca, lado):
        if not 0 <= l < self.n_camadas:
            self.falha(no.args[0], f'layer {l} does not exist', f'Layer goes from 0 to {self.n_camadas - 1}')
        if not conceito:
            self.falha(no.args[1], 'this concept is empty: everything in it cancelled out')
        if not 0 < forca <= 3:
            self.falha(no.args[2], f'strength {forca:g} is out of range', f'it goes from above 0 to 3; {no.nome} already sets the direction')
        self.plano['camadas'].append({'camada': l, 'conceito': dict(conceito), 'forca': lado * forca, 'linha': no.linha})

    def f_Remove(self, no, l, conceito, forca=1.0):
        self.camada(no, l, conceito, forca, 1)

    def f_Reinforce(self, no, l, conceito, forca=1.0):
        self.camada(no, l, conceito, forca, -1)

    def f_In(self, no, situacao, amostras=tuple(ling_frente_PADRAO)):
        return 'in', no.args[0].nome if no.args[0].tipo == 'nome' else 'situation', situacao, amostras

    def f_Answer(self, no, pergunta, texto):
        self.cheio(no, 0, pergunta, 'question')
        texto = self.cheio(no, 1, texto, 'text')
        if pergunta in self.respostas:
            self.falha(no, f'this question already has an Answer on line {self.respostas[pergunta]}: "{pergunta}"', 'keep only one of them')
        self.respostas[pergunta] = no.linha
        self.plano['regras'].append({'nome': self.nome_regra(f'Answer@L{no.linha}'), 'linha': no.linha, 'tipo': 'resposta',
                                     'pergunta': pergunta, 'texto': texto, 'parar': True})

    def f_Protect(self, no, pergunta):
        self.cheio(no, 0, pergunta, 'question')
        self.plano['proteja'].append((pergunta, no))                    # o no vira linha no fim, depois do confronto com Answer

    def f_Expect(self, no, pergunta, resposta):
        self.cheio(no, 0, pergunta, 'question')
        self.cheio(no, 1, resposta, 'expected text')
        self.plano['espere'].append((pergunta, resposta, no.linha))

    def f_ExpectFewer(self, no, perguntas, palavras):
        self.plano['taxas'].append({'perguntas': list(perguntas), 'palavras': list(palavras), 'mais': no.nome == 'ExpectMore', 'linha': no.linha})

    f_ExpectMore = f_ExpectFewer

    def f_Print(self, no, *valores):
        self.plano['avisos'].append((no.linha, ' '.join(_escreve(v, a.t) for v, a in zip(valores, no.args))))

    # ---- regras
    def nome_regra(self, base):
        n = self.nomes[base] = self.nomes.get(base, 0) + 1
        return base if n == 1 else f'{base}#{n}'

    def palavra(self, corpo):
        no = corpo[0].chamada
        return self.cheio(no, 0, self.valor(no.args[0]), 'word')

    def regra_se(self, no, cond):
        """if de Condition -> regra com um pedido por amostra e por combinacao de dentro/fora das situacoes"""
        folhas = _folhas(cond)
        amostras = folhas[0][3]
        if any(f[3] != amostras for f in folhas):
            self.falha(no, 'every In of this if must use the same Samples')
        if len(amostras) < MIN_AMOSTRAS:
            self.falha(no, f'In needs at least {MIN_AMOSTRAS} samples, and this one has {len(amostras)}', 'add more questions to the Samples')
        sits = list(dict.fromkeys(f[2] for f in folhas))
        if len(sits) > MAX_SITUACOES:
            self.falha(no, f'an if can combine up to {MAX_SITUACOES} situations, and this one has {len(sits)}')
        texto, casos, visto = _escreve_condicao(cond), [], {}
        for i, a in enumerate(amostras):
            for bits in itertools.product((True, False), repeat=len(sits)):
                frases = [s[0] if b else s[1] for s, b in zip(sits, bits)]
                prompt = ' '.join([a] + [f for f in frases if f])
                dentro = _vale(cond, dict(zip(sits, bits)))
                if visto.setdefault(prompt, dentro) != dentro:
                    self.falha(no, 'the same question would be both inside and outside this condition',
                               'give the second phrase, the outside one, to every Situation')
                casos.append({'prompt': prompt, 'dentro': dentro, 'amostra': i})
        if len({c['dentro'] for c in casos}) == 1:
            self.falha(no, f'the condition {texto} is {"always" if casos[0]["dentro"] else "never"} true', 'it has to separate two groups of questions')
        self.plano['regras'].append({'nome': self.nome_regra(f'If@L{no.linha}'), 'linha': no.linha, 'tipo': 'comeco',
                                     'palavra': self.palavra(no.entao), 'senao': self.palavra(no.senao) if no.senao else None,
                                     'condicao': texto, 'casos': casos})


# ---------------------------------------------------------------- entrada

def _estatica(fonte):
    """(arvore ou None, erros em ordem de linha) sem executar nada"""
    fonte = fonte.lstrip('\ufeff').replace('\r\n', '\n').replace('\r', '\n')
    pedacos, erros = _separa(fonte)
    prog = None
    if not erros:
        leitor = _Leitor(pedacos)
        prog, erros = leitor.programa(), leitor.erros
        if not leitor.quebrou:
            conf = _Conferencia(prog)
            conf.tudo()
            erros = erros + conf.erros
    return prog, sorted(erros, key=lambda e: (e.linha, e.coluna))


def _compila(fonte, contexto):
    """(plano ou None, erros)"""
    if sys.getrecursionlimit() < 20_000:                                # 200 chamadas da linguagem gastam milhares das do Python
        sys.setrecursionlimit(20_000)
    try:
        prog, erros = _estatica(fonte)
        return (None, erros[:MAX_ERROS]) if erros else (_Execucao(prog, contexto).roda(), [])
    except ErroFonte as e:
        return None, [e]
    except RecursionError:
        return None, [ErroFonte(1, 1, 'the program is nested too deep', 'split it into smaller parts')]


def compila(fonte, contexto=None):
    """Programa -> plano. contexto = {'regions': [ids] ou None, 'layers': int}. Erro -> ErroFonte (o primeiro).
    {'camadas': [{'camada', 'conceito': {id: coef}, 'forca', 'linha'}],
     'regras': [{'nome', 'linha', 'tipo': 'resposta', 'pergunta', 'texto', 'parar'} |
                {'nome', 'linha', 'tipo': 'comeco', 'palavra', 'senao', 'condicao', 'casos': [{'prompt', 'dentro', 'amostra'}]}],
     'proteja': [(pergunta, linha)], 'espere': [(pergunta, resposta, linha)],
     'taxas': [{'perguntas', 'palavras', 'mais', 'linha'}], 'avisos': [(linha, texto)]}"""
    plano, erros = _compila(fonte, contexto)
    if erros:
        raise erros[0]
    return plano


def confere(fonte, contexto=None):
    """Para a tela: ({'ok', 'erros': [{'linha', 'coluna', 'msg', 'dica'}]}, plano ou None)"""
    plano, erros = _compila(fonte, contexto)
    return {'ok': not erros, 'erros': [{'linha': e.linha, 'coluna': e.coluna, 'msg': e.msg, 'dica': e.dica} for e in erros]}, plano
