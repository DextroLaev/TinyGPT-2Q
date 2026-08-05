import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import math
import torch.nn as nn
import torch
from model import Decoder,Transformer
from embedding import *
import config
from dataloader import build_dataloaders
import sacrebleu


import torch.optim as optim
from tokenizer import GPT2Tokenizer
import wandb

def init_weights(model):
    for name,module in model.named_modules():
        if isinstance(module,nn.Linear):
            std = 0.02
            if name.endswith('fc2') or name.endswith('linear'):
                std = 0.02 / math.sqrt(2 * config.DECODER_BLOCKS)
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

def configure_optimizer(model, lr, betas, weight_decay):
    decay, no_decay = [], []
    for p_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else no_decay).append(param)
 
    optim_groups = [
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ]
    return optim.AdamW(optim_groups, lr=lr, betas=betas)
 
class Logger(object):
    def __init__(self, filename="training.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return self.terminal.isatty()
 
 
class WarmupScheduler:
    """Learning rate scheduler with warmup"""
    def __init__(self, optimizer, d_model, warmup_steps=4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0
 
    def step(self):
        self.step_num += 1
        lr = self.d_model ** (-0.5) * min(self.step_num ** (-0.5),
                                           self.step_num * self.warmup_steps ** (-1.5))
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr

    def state_dict(self):
        return {'step_num':self.step_num}

    def load_state_dict(self,state):
        self.step_num = state['step_num']

# def save_checkpoints(model,optimizer,scheduler,step,best_val_loss,is_best=False):
#     os.makedirs(config.CHECKPOINT_DIR,exist_ok=True)
#     checkpoint = {
#         'step':step,
#         'model_state_dict':model.state_dict(),
#         'optimizer_state_dict':optimizer.state_dict(),
#         'scheduler_state_dict':scheduler.state_dict(),
#         'best_val_loss':best_val_loss
#     }
#     torch.save(checkpoint,config.CHECKPOINT_PATH)
#     torch.save(checkpoint,os.path.join(config.CHECKPOINT_DIR,'latest.pt'))
#     if is_best:
#         torch.save(checkpoint,os.path.join(config.CHECKPOINT_DIR,'best.pt'))

# def load_checkpoint(model,optimizer,scheduler,logger):
#     global_step,best_val_loss = 0,float('-inf')
#     if os.path.exists(config.CHECKPOINT_PATH):
#         logger.info(f"Resuming from checkpoint: {config.CHECKPOINT_PATH}")
#         ckpt = torch.load(config.CHECKPOINT_PATH, map_location=config.device)

#         model.load_state_dict(ckpt["model_state_dict"])
#         optimizer.load_state_dict(ckpt["optimizer_state_dict"])
#         if "scheduler_state_dict" in ckpt:
#             scheduler.load_state_dict(ckpt["scheduler_state_dict"])
#         else:
#             scheduler.step_num = ckpt.get("step", 0)
#         global_step = ckpt.get("step", 0)
#         best_val_loss = ckpt.get("best_val_loss", float("inf"))
#         logger.info(f"Resumed at step {global_step}")
#     return global_step, best_val_loss

def train_step(model,train_loader,criterion,optimizer,scheduler,global_step,best_val_loss,val_loader,tokenizer,eot_id,prompt_len,max_new_tokens):
    model.train()

    total_loss = 0.0
    running_loss = 0.0

    optimizer.zero_grad()

    for batch_idx, (x, y) in enumerate(train_loader):

        x = x.to(config.device)
        y = y.to(config.device)

        logits = model(x)

        logits = logits.contiguous().view(-1, logits.size(-1))
        targets = y.contiguous().view(-1)

        loss = criterion(logits, targets)
        loss = loss / config.GRAD_ACCUM_STEPS
        loss.backward()

        batch_loss = loss.item() * config.GRAD_ACCUM_STEPS
        total_loss += batch_loss
        running_loss += batch_loss

        if (batch_idx + 1) % config.GRAD_ACCUM_STEPS == 0:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.GRAP_CLIP
            )

            optimizer.step()
            optimizer.zero_grad()

            lr = scheduler.step()

            global_step += 1

            if global_step % config.LOG_INTERVAL == 0:
                avg_loss = running_loss / (batch_idx+1)

                print(
                    f"Step {global_step}/{config.MAX_STEPS} | "
                    f"Batch Loss {batch_loss:.4f} | "
                    f"Avg Loss {avg_loss:.4f} | "
                    f"PPL {math.exp(avg_loss):.4f}",
                    flush=True
                )

                # wandb.log({
                #     "global_step": global_step,
                #     "train/batch_loss": batch_loss,
                #     "train/running_avg_loss": avg_loss,
                #     "train/running_perplexity": math.exp(avg_loss),
                #     "train/lr": optimizer.param_groups[0]["lr"],
                # })

                checkpoint = {
                    "step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                }

                torch.save(checkpoint,config.CHECKPOINT_PATH)
                torch.save(checkpoint,os.path.join(config.CHECKPOINT_DIR,"latest.pt"))

            if global_step >= config.MAX_STEPS:

                epoch_loss = total_loss / (batch_idx + 1)

                # wandb.log({
                #     "train/epoch_loss": epoch_loss,
                #     "train/epoch_perplexity": math.exp(epoch_loss),
                # })

                return global_step, best_val_loss, True

    if (batch_idx + 1) % config.GRAD_ACCUM_STEPS != 0:

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.GRAP_CLIP,
        )

        optimizer.step()
        optimizer.zero_grad()

        scheduler.step()

    epoch_loss = total_loss / len(train_loader)

    # wandb.log({
    #     "train/epoch_loss": epoch_loss,
    #     "train/epoch_perplexity": math.exp(epoch_loss),
    # })

    return global_step, best_val_loss, False

def evaluate(model,val_loader,criterion):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for x,y in val_loader:
            x = x.to(config.device)
            y = y.to(config.device)
            logits = model(x)
            logits = logits.contiguous().view(-1, logits.size(-1))
            targets = y.contiguous().view(-1)
 
            loss = criterion(logits, targets)
            total_loss += loss.item()
 
    return total_loss / len(val_loader)


def evaluate_BLEU(model, val_loader, tokenizer, eot_id, prompt_len, max_new_tokens, max_samples=200):
    model.eval()
    predictions = []
    references = []
    total = 0
 
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(config.device)
            y = y.to(config.device)
 
            batch_size = x.size(0)
            for i in range(batch_size):
                if total >= max_samples:
                    break
 
                # prompt = first prompt_len tokens of this window
                prompt = x[i, :prompt_len].unsqueeze(0)
                # reference continuation = the tokens y actually has right after the prompt
                ref_ids = y[i, prompt_len - 1: prompt_len - 1 + max_new_tokens].tolist()
 
                pred_ids = model.generate(prompt, max_new_tokens, eos_id=eot_id)
                pred_ids = pred_ids[0, prompt_len:].tolist()
 
                pred_str = tokenizer.decode(pred_ids)
                ref_str = tokenizer.decode(ref_ids)
 
                predictions.append(pred_str)
                references.append(ref_str)
                total += 1
 
            if total >= max_samples:
                break
 
    model.train()
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    return bleu.score

if __name__ == '__main__':
    sys.stdout = Logger("training.log")
    sys.stderr = sys.stdout
 
    torch.manual_seed(1337)
 
    print()
    print('=' * 10, 'Configurations used', '=' * 10)
    print('Device: ', config.device)
    print('Embedding size: ', config.N_EMBED)
    print('Dropout-rate: ', config.DROPOUT)
    print('Batch size: ', config.BATCH_SIZE)
    print('Context window: ', config.CONTEXT_WINDOW)
    print('Accumulation steps: ', config.GRAD_ACCUM_STEPS)
    print('=' * 41)
 
    print('\nData Loading...')
    train_loader, val_loader, _ = build_dataloaders()
    tokenizer = GPT2Tokenizer()
    tokenizer.load(config.DATA_DIR)
    eot_id = tokenizer.encode("<|endoftext|>")[0]
    bleu_prompt_len = config.CONTEXT_WINDOW // 2
    bleu_gen_len = config.CONTEXT_WINDOW // 2

    # wandb.init(
    #     project="GPT2-From-Scratch",
    #     name="TinyStories-2",    
    #     config={
    #         "lr": config.LR,
    #         "batch_size": config.BATCH_SIZE,
    #         "embedding": config.N_EMBED,
    #         "heads": config.N_HEAD,
    #         "layers": config.DECODER_BLOCKS,
    #         "context_window": config.CONTEXT_WINDOW,
    #         "vocab_size": config.VOCAB_SIZE,
    #         "grad_accum": config.GRAD_ACCUM_STEPS,
    #         }
    #     )

    # create model
    decoder = Decoder(embed_dim=config.N_EMBED,n_heads=config.N_HEAD,n_decoder_modules=config.DECODER_BLOCKS,
                      ).to(config.device)

    target_embed = InputEmbedding(embedding_dim=config.N_EMBED,
                                  vocab_size=config.VOCAB_SIZE,
                                  ).to(config.device)

    model = Transformer(decoder=decoder,embedding_dim=config.N_EMBED,
                        target_embed=target_embed,output_vocab_size=config.VOCAB_SIZE).to(config.device)
    
    init_weights(model)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = configure_optimizer(
        model,
        lr=config.LR,
        betas=(config.BETA1, config.BETA2),
        weight_decay=config.WEIGHT_DECAY,
    )
    warmup_scheduler = WarmupScheduler(optimizer, d_model=config.N_EMBED, warmup_steps=config.WARMUP_STEPS)
 
    print('Total parameters: ', sum(p.numel() for p in model.parameters()) / 1000000)
    global_step = 0
    best_val_loss = float('inf')

    if os.path.exists(config.CHECKPOINT_PATH):
        print(f"Resuming from checkpoint: {config.CHECKPOINT_PATH}")

        ckpt = torch.load(config.CHECKPOINT_PATH, map_location=config.device)

        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        global_step = ckpt.get("step", 0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        warmup_scheduler.step_num = global_step

        print(f"Resumed at step {global_step}")
    
        print('\nTraining started.... \n')

    while global_step < config.MAX_STEPS:

        global_step, best_val_loss, finished = train_step(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=warmup_scheduler,
            global_step=global_step,
            best_val_loss=best_val_loss,
            val_loader=val_loader,
            tokenizer=tokenizer,
            eot_id=eot_id,
            prompt_len=bleu_prompt_len,
            max_new_tokens=bleu_gen_len,
        )

        if finished:
            break

    wandb.finish()