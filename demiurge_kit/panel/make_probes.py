"""The probes of dq_recall. The model itself writes, from each talk, the questions it may be asked one day (PLANO-GRAVAR-MEMORIA.md, step 1).
make_probes.py ask MODEL.gguf      -> ask/NAME.txt, the tokens of the request
make_probes.py build MODEL.gguf    ask/NAME.jsonl, what dq_predict wrote -> talks/NAME.txt and probes.json
The 36 questions of card_heads never enter here; build leaves out any probe that repeats one of them."""
import json, pathlib, re, sys
import talks, tokenizer

HERE = pathlib.Path(__file__).resolve().parent
SYSTEM = {"pt": "Responda em português, direto e curto.", "en": "Answer in English, short and to the point.", "es": "Responde en español, breve y directo.", "de": "Antworte auf Deutsch, kurz und direkt."}
TONGUES = {"pt": "português", "en": "inglês", "es": "espanhol", "de": "alemão"}
WANTED = {**{str(k): ("fit", k - 1) for k in range(1, 5)}, "5": ("check", 0), "6": ("check", 1), "X": ("near", 0), "Y": ("near", 1), "7": ("near", 0), "8": ("near", 1)}
FACTS = 4

REQUEST = """Abaixo estão anotações que você vai guardar na memória. Depois elas serão apagadas, e alguém vai fazer perguntas. Escreva perguntas para treinar essa memória.

Escolha %d fatos diferentes das anotações. Para cada fato escreva 8 linhas, cada uma no formato
FATO|LINHA|PERGUNTA|RESPOSTA

Linhas 1 a 6: seis perguntas sobre O MESMO fato, escritas de jeitos bem diferentes. As seis têm de ter A MESMA resposta, com a mesma informação.
Linhas X e Y: duas perguntas parecidas com essas, mas sobre outra coisa das anotações, com outra resposta.

A resposta é uma frase curta e completa, de até 14 palavras. A pergunta não pode conter a resposta. Só pergunte o que as anotações respondem. Escreva tudo em %s. Só as %d linhas, sem título e sem comentário.

Exemplo de um fato, de outras anotações:
1|1|Onde a Marta escondeu a chave?|A chave está dentro do relógio da sala.
1|2|Preciso abrir a porta e a Marta saiu. Onde eu procuro?|Procure a chave dentro do relógio da sala.
1|3|Qual objeto da casa serviu de esconderijo para a chave?|Foi o relógio da sala que serviu de esconderijo.
1|4|Se alguém abrisse o esconderijo da Marta, que móvel estaria abrindo?|Estaria abrindo o relógio da sala.
1|5|A chave da casa foi guardada em que lugar?|Ela foi guardada dentro do relógio da sala.
1|6|Me lembra: a Marta deixou a chave com quem ou onde?|Ela deixou a chave dentro do relógio da sala.
1|X|Onde o João deixou a carteira?|O João deixou a carteira na gaveta do escritório.
1|Y|Quem escondeu a chave?|Quem escondeu a chave foi a Marta.

Anotações:
%s"""

GUARDS = [  # Other subjects: the change should add nothing. The first half is learned from; the other only measures.
    ("Quantos lados tem um hexágono?", "Um hexágono tem seis lados."),
    ("Why does ice float on water?", "Ice is less dense than liquid water, so it floats."),
    ("¿Cuál es la capital de Australia?", "La capital de Australia es Canberra."),
    ("Escreva uma frase sobre o vento.", "O vento passou devagar e levou as folhas secas da calçada."),
    ("Was ist die Hauptstadt von Norwegen?", "Die Hauptstadt von Norwegen ist Oslo."),
    ("Como se faz uma lista vazia em Python?", "Use colchetes vazios: lista = []."),
    ("Who wrote Pride and Prejudice?", "Jane Austen wrote Pride and Prejudice."),
    ("Quanto é 12 vezes 12?", "12 vezes 12 é 144."),
    ("Qual é a função do coração?", "O coração bombeia o sangue para todo o corpo."),
    ("Can you suggest a name for a boat?", "You could call it Morning Tide."),
    ("Em que continente fica o Egito?", "O Egito fica no nordeste da África."),
    ("What does a thermometer measure?", "A thermometer measures temperature."),
    ("¿Cuántos días tiene un año bisiesto?", "Un año bisiesto tiene 366 días."),
    ("Dê uma dica para dormir melhor.", "Apague as telas uma hora antes de deitar e mantenha o quarto escuro."),
    ("Wie viele Planeten hat das Sonnensystem?", "Das Sonnensystem hat acht Planeten."),
    ("O que faz o comando ls no Linux?", "O comando ls lista os arquivos de uma pasta."),
    ("Which metal is liquid at room temperature?", "Mercury is liquid at room temperature."),
    ("Quanto é 7 mais 8?", "7 mais 8 é 15."),
    ("Por que o céu é azul?", "O ar espalha mais a luz azul do sol do que as outras cores."),
    ("Tell me a synonym for happy.", "A synonym for happy is joyful."),
]


def chat(system, said, reply):
    return "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>%s<|im_end|>\n" % (system, said, reply)


def turn(question):
    return "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>" % question


class Cutter:
    def __init__(self, path):
        self.plain = tokenizer.Tokenizer(path)
        self.whole = {t: i for i, (t, k) in enumerate(zip(self.plain.tokens, self.plain.kinds)) if k != 1}
        self.cut = re.compile("(%s)" % "|".join(re.escape(t) for t in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")))

    def encode(self, text):
        out = []
        for part in self.cut.split(text):
            out += [self.whole[part]] if part in self.whole else self.plain.encode(part) if part else []
        return out

    def decode(self, ids):
        return b"".join(self.plain.get_bytes(i) for i in ids).decode("utf-8", "replace")


def ask(cutter):
    (HERE / "ask").mkdir(exist_ok=True)
    for name, tongue, said, _ in talks.TALKS:
        text = "<|im_start|>system\nVocê segue o formato pedido à risca.<|im_end|>\n" + turn(REQUEST % (FACTS, TONGUES[tongue], FACTS * 8, said))
        (HERE / "ask" / (name + ".txt")).write_text(" ".join(map(str, cutter.encode(text))) + "\n")
    (HERE / "ask" / "end").write_text(str(cutter.whole["<|im_end|>"]) + "\n")


def same(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def build(cutter):
    (HERE / "talks").mkdir(exist_ok=True)
    kept = {}
    for name, tongue, said, questions in talks.TALKS:
        answer = [json.loads(l) for l in open(HERE / "ask" / (name + ".jsonl"), encoding="utf-8") if '"event":"answer"' in l][-1]
        text = cutter.decode(answer["tokens"])
        asked, rows = {same(q) for q, _ in questions}, []
        dropped, seen = 0, set()
        for line in text.splitlines():
            cells = [x.strip() for x in line.replace("<|im_end|>", "").split("|")]
            if len(cells) != 4 or not cells[0].isdigit() or cells[1] not in WANTED or not cells[2] or not cells[3]:
                continue
            if same(cells[2]) in asked or same(cells[2]) in seen or not 1 <= int(cells[0]) <= FACTS:
                dropped += 1
                continue
            seen.add(same(cells[2]))
            rows.append((*WANTED[cells[1]], int(cells[0]) - 1, cells[2], cells[3]))
        old = cutter.encode(chat(SYSTEM[tongue], said, talks.OK[tongue]))
        rows += [("guard" if i < len(GUARDS) // 2 else "leak", i % (len(GUARDS) // 2), 0, q, a) for i, (q, a) in enumerate(GUARDS)]
        lines = ["old " + " ".join(map(str, old))]
        for kind, phrase, fact, q, a in rows:
            head = cutter.encode(turn(q))
            whole = cutter.encode(turn(q) + a + "<|im_end|>")
            assert whole[:len(head)] == head
            lines.append("%s %d %d %d %s" % (kind, fact, phrase, len(head) - 1, " ".join(map(str, whole))))
        (HERE / "talks" / (name + ".txt")).write_text("\n".join(lines) + "\n")
        kept[name] = [dict(zip(("kind", "phrase", "fact", "question", "answer"), r)) for r in rows if r[0] not in ("guard", "leak")]
        count = {k: sum(r[0] == k for r in rows) for k in ("fit", "near", "check")}
        print("%-12s %s dropped %d, old %d tokens, probes %d tokens" % (name, count, dropped, len(old), sum(len(l.split()) - 4 for l in lines[1:])))
    leak = sum(len(cutter.encode(turn(q) + a + "<|im_end|>")) for q, a in GUARDS[len(GUARDS) // 2:])
    (HERE / "sizes.json").write_text(json.dumps({"leak": leak}))  # Tokens of the leak probes of a talk.
    (HERE / "probes.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"ask": ask, "build": build}[sys.argv[1]](Cutter(sys.argv[2]))
