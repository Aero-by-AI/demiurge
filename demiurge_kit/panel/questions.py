"""What the model asks itself about a talk before it sleeps, and the probes made of it. The questions of the grade never enter."""
import json, re
import make_probes as M, talks

REQUEST = """Abaixo estão anotações que você vai guardar na memória. Depois elas serão apagadas, e alguém vai fazer perguntas. Escreva perguntas para treinar essa memória.

Passe por TODOS os fatos das anotações, um por um, na ordem, até no máximo 9 fatos: cada nome, número, data, lugar, motivo e proibição. Para cada fato escreva 5 linhas, cada uma no formato
FATO|LINHA|PERGUNTA|RESPOSTA

As cinco perguntas são sobre O MESMO fato, escritas de jeitos bem diferentes, e têm A MESMA resposta. A resposta é curta, de até 10 palavras. A pergunta não pode conter a resposta. Escreva tudo em %s. Só as linhas, sem título e sem comentário.

Exemplo de um fato, de outras anotações:
1|1|Onde a Marta escondeu a chave?|A chave está dentro do relógio da sala.
1|2|Preciso abrir a porta e a Marta saiu. Onde eu procuro?|Dentro do relógio da sala.
1|3|Qual objeto da casa serviu de esconderijo para a chave?|O relógio da sala.
1|4|A chave da casa foi guardada em que lugar?|Dentro do relógio da sala.
1|5|Me lembra: a Marta deixou a chave com quem ou onde?|Dentro do relógio da sala.

Anotações:
%s"""

def request(t): return M.chat("Responda exatamente no formato pedido.", REQUEST % (M.TONGUES[t[1]], t[2]), "").split("<|im_start|>assistant")[0] + M.turn("x").split("x<|im_end|>\n")[-1]
flat = lambda s: re.sub(r"\W+", " ", s.lower()).strip()

def read(text, t):
    graded = {flat(q) for q, _ in t[3]}; rows = []; dropped = 0
    for line in text.splitlines():
        c = [x.strip() for x in line.split("|")]
        if len(c) != 4 or not c[1].isdigit() or not c[2] or not c[3]: continue
        if flat(c[2]) in graded: dropped += 1; continue
        k = (int(c[1]) - 1) % 5; rows.append(("check" if k == 4 else "fit", k % 4, c[2], c[3])) # Some lines come numbered from 1 to 45.
    return rows, dropped

def common(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
    return n

def lines(C, rows, words=None):
    """`probe` orders. words: a text to learn from instead of the questions (control)."""
    start = common(C.encode(M.turn("Azul")), C.encode(M.turn("7 x"))); out = []
    def add(kind, fold, q, a):
        head, whole = C.encode(M.turn(q)), C.encode(M.turn(q) + a + "<|im_end|>"); out.append(f"probe {kind} {fold} {start} {len(head) - 1} {' '.join(map(str, whole))}")
    if words is None:
        for kind, fold, q, a in rows: add(kind, fold, q, a)
    else:
        for i, s in enumerate(x for x in re.split(r"(?<=[.:])\s+", words) if len(x) > 12):
            ids = C.encode(s); out.append(f"probe fit {i % 4} 0 0 {' '.join(map(str, ids))}")
        for kind, fold, q, a in rows:
            if kind == "check": add(kind, fold, q, a)
    half = len(M.GUARDS) // 2
    for i, (q, a) in enumerate(M.GUARDS): add("guard" if i < half else "leak", i % 4, q, a)
    return out
