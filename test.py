import torch
from model import *
from embedding import *
import config
import time

from tokenizer import GPT2Tokenizer


@torch.no_grad()
def generate_text(model,tokenizer,prompt,max_new_tokens,eot_id):
    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids],dtype=torch.long,device=config.device)
    context_window = config.CONTEXT_WINDOW
    print(prompt, end="", flush=True)

    tokens_generated = 0

    start_time = time.perf_counter()
    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= context_window else idx[:, -context_window:]

        logits = model(idx_cond)
        logits = logits[:,-1,:]
        next_token = torch.argmax(logits,dim=-1,keepdim=True)
        token = next_token.item()
        if token == eot_id:            
            break
        tokens_generated += 1
        idx = torch.cat([idx,next_token],dim=1)
        text = tokenizer.decode([token])
        if text != '<|endoftext|>':
            print(text,end='',flush=True)         
    total_time = time.perf_counter() - start_time
    print()
    print(f'\n\nspeed: {tokens_generated/total_time:.2f} tokens/sec | Total tokens = {tokens_generated}')

if __name__ == '__main__':
    max_new_tokens = 1000
 
    torch.manual_seed(1337)
 
    print()
    print('=' * 10, 'Configurations used', '=' * 10)
    print('Device: ', config.device)
    print('Embedding size: ', config.N_EMBED)
    print('Context window: ', config.CONTEXT_WINDOW)
    
    print('=' * 41)
 
    print("Loading Tokenizer..")
    tokenizer = GPT2Tokenizer()
    tokenizer.load(config.DATA_DIR)

    eot_id = tokenizer.tokenizer.token_to_id("<|endoftext|>")
    
    
    decoder = Decoder(embed_dim=config.N_EMBED,n_heads=config.N_HEAD,n_decoder_modules=config.DECODER_BLOCKS,).to(config.device)

    target_embed = InputEmbedding(embedding_dim=config.N_EMBED,vocab_size=config.VOCAB_SIZE).to(config.device)

    model = Transformer(decoder=decoder,embedding_dim=config.N_EMBED,target_embed=target_embed,output_vocab_size=config.VOCAB_SIZE).to(config.device)    
    
    print(f'Total parameters: {sum(p.numel() for p in model.parameters()) / 1000000:.2f}M')
    
    print(f"Loading checkpoint: {config.CHECKPOINT_PATH}")

    ckpt = torch.load(config.CHECKPOINT_PATH, map_location=config.device,weights_only=True)

    model.load_state_dict(ckpt["model_state_dict"])        
    model.eval()
    print("Interactive mode. Type 'quit' to exit.\n")
    while True:
        prompt = input(">>> ")
        if prompt.strip().lower() in ("quit", "exit"):
            break
        output = generate_text(model, tokenizer, prompt, max_new_tokens, eot_id)        
        print("-" * 40)

    
    