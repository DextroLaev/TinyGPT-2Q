import torch
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model Parameters
DECODER_BLOCKS = 12
VOCAB_SIZE = 12000
N_HEAD = 12
N_EMBED = 768

# SET CONTEXT WINDOW = 1024 ( GPT2 )
CONTEXT_WINDOW = 512


# Training-config
BATCH_SIZE=28
EPOCHS = 100
LR = 2e-4
WARMUP_STEPS = 2000
WEIGHT_DECAY = 0.1
GRAP_CLIP =  1
BETA1 = 0.9
BETA2 = 0.95
GRAD_ACCUM_STEPS = 8
MAX_STEPS = 100000
DROPOUT = 0.1

LOG_INTERVAL = 100
EVAL_INTERVAL = 1000
BLEU_INTERVAL = 5000

# Data
DATA_DIR = 'data'
TOKENIZER_VOCAB_SIZE = 12000
TRAIN_BIN = os.path.join(DATA_DIR,'train.bin')
VAL_BIN = os.path.join(DATA_DIR,'val.bin')
TOKENIZER_PATH = os.path.join(DATA_DIR,'tokenizer.json')
CHECKPOINT_DIR = "./checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "ckpt.pt")
