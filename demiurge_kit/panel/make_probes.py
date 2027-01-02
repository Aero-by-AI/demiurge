"""Texts and tokens for the probes of a memory: the templates of a turn, and the questions of other subjects that it must not change."""
import re
import tokenizer

SYSTEM = {"same": "Answer in the language of the user, short and to the point.", "pt": "Responda em português, direto e curto.", "en": "Answer in English, short and to the point.", "es": "Responde en español, breve y directo.", "de": "Antworte auf Deutsch, kurz und direkt."}
TONGUES = {"same": "the language of the notes", "pt": "Portuguese", "en": "English", "es": "Spanish", "de": "German"}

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
