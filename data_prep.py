# import os
# import numpy as np
# from datasets import load_dataset
# import pickle
# from bpe import BPETokenizer
# import config
# from tqdm import tqdm

# def get_train_tokenizer(train_texts):
#     os.makedirs(config.DATA_DIR,exist_ok=True)
#     if os.path.exists(config.TOKENIZER_PATH):
#         print(f'Loading existing tokenizer from {config.TOKENIZER_PATH}')
#         with open(config.TOKENIZER_PATH,'rb') as r:
#             tokenizer = pickle.load(r)
#         return tokenizer

#     print("Tokenizer doesn't exists.")
#     print(f'Training BPE tokenizer, target vocab size = {config.TOKENIZER_VOCAB_SIZE}')
#     tokenizer = BPETokenizer(config.TOKENIZER_VOCAB_SIZE)
#     tokenizer.train(train_texts)
#     tokenizer.vocab.add('<|endoftext|>')
#     tokenizer.build_vocab_ids()

#     with open(config.TOKENIZER_PATH,'wb') as f:
#         pickle.dump(tokenizer,f)
    
#     print(f'Tokenizer trained. Final vocab size: {len(tokenizer.vocab)}')
#     return tokenizer


# def encode_split(lines,tokenizer,eot_id):
#     all_ids = []
#     for line in tqdm(lines,desc='encoding'):
#         line = line.strip()
#         if not line:
#             continue
            
#         all_ids.extent(tokenizer.encode(line))
#         all_ids.append(eot_id)
#     return all_ids

# def write_bin(ids,path):
#     arr = np.array(ids,dtype=np.uint16)
#     arr.tofile(path)
#     print(f'Wrote {len(arr):,} tokens to {path}')

# def main():
#     os.makedirs(config.DATA_DIR,exist_ok=True)
#     print('Loading WikiText-103 data..')
#     dataset = load_dataset('wikitext','wikitext-103-raw-v1')
#     train_lines = [t for t in dataset['train']['text'] if t.strip()]
#     val_lines = [t for t in dataset['validation']['text'] if t.strip()]
#     print(f'Train lines: {len(train_lines):,} val_lines: {len(val_lines):,}')

#     tokenizer = get_train_tokenizer(train_lines)
#     eot_id = tokenizer.stoi['<|endoftext|>']

#     actual_vocab_size = len(tokenizer.vocab)
#     print(f"NOTE: set config.VOCAB_SIZE = {actual_vocab_size} to match the trained tokenizer")

#     print("Encoding train split...")
#     train_ids = encode_split(train_lines, tokenizer, eot_id)
#     write_bin(train_ids, config.TRAIN_BIN)
 
#     print("Encoding val split...")
#     val_ids = encode_split(val_lines, tokenizer, eot_id)
#     write_bin(val_ids, config.VAL_BIN)
 
#     print("Done.")


# if __name__ == '__main__':
#     main()




import os
import numpy as np
from datasets import load_dataset
from tokenizer import GPT2Tokenizer
from tqdm import tqdm
from config import DATA_DIR, TRAIN_BIN, VAL_BIN, TOKENIZER_VOCAB_SIZE as VOCAB_SIZE


def get_tokenizer(train_lines):

    vocab = os.path.join(DATA_DIR, "vocab.json")
    merges = os.path.join(DATA_DIR, "merges.txt")

    tokenizer = GPT2Tokenizer()

    if os.path.exists(vocab) and os.path.exists(merges):
        print("Loading tokenizer...")
        tokenizer.load(DATA_DIR)

    else:
        print("Training tokenizer...")
        tokenizer.train(train_lines,vocab_size=VOCAB_SIZE,save_dir=DATA_DIR)

    return tokenizer


def encode_split(lines, tokenizer):

    ids = []
    eot = tokenizer.encode("<|endoftext|>")[0]
    for line in tqdm(lines):
        line = line.strip()
        if not line:
            continue
        ids.extend(tokenizer.encode(line))
        ids.append(eot)
    return ids

def write_bin(ids, path):
    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(path)
    print(path, len(arr))

def main():
    print("Loading TinyStories...")
    dataset = load_dataset("roneneldan/TinyStories")
    train_lines = [
        t for t in dataset["train"]["text"]
        if t.strip()
        ]

    val_lines = [
        t for t in dataset["validation"]["text"]
        if t.strip()
        ]

    tokenizer = get_tokenizer(train_lines)

    print("Vocabulary size =", tokenizer.vocab_size)

    train_ids = encode_split(train_lines, tokenizer)
    val_ids = encode_split(val_lines, tokenizer)

    write_bin(train_ids, TRAIN_BIN)
    write_bin(val_ids, VAL_BIN)


if __name__ == "__main__":
    main()