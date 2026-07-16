from tokenizers import ByteLevelBPETokenizer
import os

class GPT2Tokenizer:

    def __init__(self):
        self.tokenizer = None

    def train(self,
              texts,
              vocab_size=12000,
              save_dir="data"):

        os.makedirs(save_dir, exist_ok=True)

        corpus_file = os.path.join(save_dir, "corpus.txt")

        with open(corpus_file, "w", encoding="utf-8") as f:
            for line in texts:
                line = line.strip()
                if line:
                    f.write(line + "\n")

        tokenizer = ByteLevelBPETokenizer()

        tokenizer.train(
            files=[corpus_file],
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=[
                "<|endoftext|>"
            ]
        )

        tokenizer.save_model(save_dir)

        self.tokenizer = tokenizer

    def load(self, save_dir="data"):

        vocab = os.path.join(save_dir, "vocab.json")
        merges = os.path.join(save_dir, "merges.txt")

        self.tokenizer = ByteLevelBPETokenizer(
            vocab,
            merges
        )

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()