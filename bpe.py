import numpy as np
import regex as re

GPT2_PATTERN = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

def bytes_to_unicode():
    bs = (
        list(range(ord('!'),ord("~")+1)) + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1)))
    
    char_c = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            char_c.append(2**8 + n)
            n += 1
    
    char_c = [chr(c) for c in char_c]
    return dict(zip(bs,char_c))

class BPETokenizer:

    def __init__(self,vocab_size):
        self.vocab_size = vocab_size
        self.vocab = set()
        self.merges = []
        self.stoi = {}
        self.itos = {}
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v:k for k,v in self.byte_encoder.items()}

    def gpt2_split(self,text):
        return GPT2_PATTERN.findall(text)

    def word_to_byte_tokens(self,word):
        word_bytes = word.encode("utf-8")
        return [self.byte_encoder[b] for b in word_bytes]

    def preprocess(self,corpus):
        store = []
        for line in corpus:
            for word in self.gpt2_split(line):
                store.append(self.word_to_byte_tokens(word))
        return store

    def get_pair_counts(self,corpus):
        count = {}
        for i in corpus:
            for j in range(len(i)-1):
                s = (i[j],i[j+1])
                count[s] = count.get(s,0) + 1
        return count

    def merge_pair(self,corpus,pair):        
        new_corpus = []
        for i in corpus:
            temp = []
            j = 0
            while j < len(i):
                if j < len(i)-1 and i[j] == pair[0] and i[j+1] == pair[1]:
                    temp.append(i[j]+i[j+1])
                    j += 2
                else:
                    temp.append(i[j])
                    j += 1
            new_corpus.append(temp)
        del corpus
        return new_corpus

    def merge_word(self,word_tokens,pair):
        temp = []
        j = 0
        while j < len(word_tokens):
            if j < len(word_tokens)-1 and word_tokens[j] == pair[0] and word_tokens[j+1] == pair[1]:
                temp.append(word_tokens[j]+word_tokens[j+1])
                j += 2
            else:
                temp.append(word_tokens[j])
                j += 1
        return temp

    def build_vocab_ids(self):
        self.stoi = {tok:i for i,tok in enumerate(sorted(self.vocab))}
        self.itos = {i:tok for tok,i in self.stoi.items()}

    def train(self,corpus):
        corpus = self.preprocess(corpus)
        self.vocab = set(self.byte_encoder.values())
        # for word in corpus:
        #     for tok in word:
        #         self.vocab.add(tok)

        while len(self.vocab) < self.vocab_size:
            counts = self.get_pair_counts(corpus)
            if not counts:
                break
                
            sorted_counts = sorted(counts.items(),key=lambda x:x[1],reverse=True)
            max_pair = sorted_counts[0][0]

            corpus = self.merge_pair(corpus,max_pair)
            self.vocab.add(max_pair[0]+max_pair[1])
            self.merges.append(max_pair)

        self.build_vocab_ids()
        return corpus

    def encode(self,text):
        # words = text.split()  # use the GPT-2 Regex here
        ids = []
        for word in self.gpt2_split(text):
            tokens = self.word_to_byte_tokens(word)
            for pair in self.merges:
                tokens = self.merge_word(tokens,pair)

            for t in tokens:
                # if t not in self.stoi:
                #     raise ValueError(f"Unknown token '{t}' - not in vocab (no byte-level fallback yet)")
                ids.append(self.stoi[t])
        return ids

    def decode(self,ids):
        tokens = [self.itos[i] for i in ids]
        text_bytes = bytearray(self.byte_decoder[c] for tok in tokens for c in tok)
        return text_bytes.decode("utf-8",errors='replace')             
