"""The words of a model, from the header of its GGUF file: texts of a program -> the numbers that the engine reads.
The tokenizer is the one of direct_query/recall, not a copy."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'direct_query' / 'recall'))
from tokenizer import Tokenizer, read_keys  # noqa: E402


class Words:
    def __init__(self, path):
        """path: the first file of the model is enough, no weight is read"""
        self.tokenizer = t = Tokenizer(path)
        keys = read_keys(path)
        kind = keys['general.architecture']
        self.layers, self.hidden = keys[f'{kind}.block_count'], keys[f'{kind}.embedding_length']
        missing = [w for w in ('<|im_start|>', '<|im_end|>', '<think>', '</think>') if w not in t.ids]
        if missing:
            raise ValueError(f"{Path(path).name} has no word {missing[0]}: this way of asking a question is not of this model")
        start, self.stop, think, thought = (t.ids[w] for w in ('<|im_start|>', '<|im_end|>', '<think>', '</think>'))
        self.before = [start, *t.encode('user\n')]
        self.after = [self.stop, *t.encode('\n'), start, *t.encode('assistant\n'), think, *t.encode('\n\n'), thought, *t.encode('\n\n')]

    def ask(self, question):
        """one turn of the user and the start of the answer, with the thinking off; the last number is the word that decides"""
        return self.before + self.tokenizer.encode(question) + self.after

    def cut(self, text):
        return self.tokenizer.encode(text)

    def read(self, tokens):
        return b''.join(map(self.tokenizer.get_bytes, tokens)).decode('utf-8', 'replace')
