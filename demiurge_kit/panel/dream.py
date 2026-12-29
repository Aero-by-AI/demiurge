"""What she asks herself about a conversation before she sleeps. Only for the solve: nothing of it goes to the circuit's file."""
import re
import make_probes as M
REQUEST = """Abaixo está um trecho de uma conversa entre JOSUÉ e VOCÊ. Você vai guardar esse trecho na memória, e depois o texto será apagado. Escreva perguntas para treinar essa memória.

Passe pelo trecho inteiro, do começo ao fim, sem pular nenhuma parte: cada nome, número, hora, lugar, objeto, cor, material, decisão, pedido, motivo, quem disse o quê, e também o jeito de falar de cada um. O que o Josué contou vem primeiro em importância. Escreva até %d fatos, na ordem em que aparecem, um por linha, no formato
FATO|PERGUNTA 1|PERGUNTA 2|PERGUNTA 3|RESPOSTA

As três perguntas são sobre O MESMO fato, escritas de jeitos bem diferentes, como o Josué faria a você ("eu" é o Josué, "você" é você). A pergunta tem de se entender sozinha, sem o trecho, e não pode conter a resposta. A resposta é curta, de até 10 palavras. Só as linhas, sem título e sem comentário.

Exemplo, de outra conversa:
1|Onde a Marta da história escondeu a chave?|Se eu quiser abrir a porta da Marta, onde procuro a chave?|Que objeto serviu de esconderijo para a chave da Marta?|Dentro do relógio da sala.
2|O que eu te pedi para fazer com as plantas?|Qual foi o meu pedido sobre o jardim?|Que tarefa das plantas ficou com você?|Regar só aos domingos.

Trecho:
%s"""
OPENERS = ["oi, voltei", "o que a gente já conversou até aqui?", "quem sou eu para você?", "me lembra o que eu te contei"]
flat = lambda s: re.sub(r"\W+", " ", s.lower()).strip()

def stretches(messages, most=3200):
    """The talk as text, in parts of about 900 tokens, cut between messages."""
    parts = [""]
    for m in messages:
        if m["role"] not in ("user", "assistant") or not m["text"].strip(): continue
        said = ("JOSUÉ: " if m["role"] == "user" else "VOCÊ: ") + m["text"].strip()
        if parts[-1] and len(parts[-1]) + len(said) > most: parts.append("")
        parts[-1] += said + "\n\n"
    return [p.strip() for p in parts if p.strip()]

def request(part):
    wish = max(5, round(len(part) / 280)); return "<|im_start|>system\nResponda exatamente no formato pedido.<|im_end|>\n" + M.turn(REQUEST % (wish, part)), 90 * wish

def read(answer):
    facts = []
    for line in answer.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 5 and all(c[1:]) and not re.match(r"(?i)pergunta", c[1]) and not any(flat(c[4]) in flat(q) for q in c[1:4]): facts.append(dict(asks=c[1:4], answer=c[4]))
    return facts

def probe(C, kind, fold, q, a):
    """a: text, or the tokens she wrote."""
    head = C.encode(M.turn(q)); whole = head + a if isinstance(a, list) else C.encode(M.turn(q) + a + "<|im_end|>")
    return f"probe {kind} {fold} {len(C.encode('<|im_start|>user' + chr(10)))} {len(head) - 1} {' '.join(map(str, whole))}"
