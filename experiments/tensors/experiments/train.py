"""
Poor man's gpt-2 training
"""

import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.backends.opt_einsum
from tqdm import tqdm

from tensors.gpt import GPT, GPTConfig
from tensors.tensor_layers import TensorLinearConfig

print(f"opt_einsum enabled?: {torch.backends.opt_einsum.enabled}")

# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
out_dir = "out"
eval_interval = 50
log_interval = 1
eval_iters = 10
eval_only = False  # if True, script exits right after the first eval
always_save_checkpoint = False  # if True, always save a checkpoint after each eval
init_from = "scratch"  # 'scratch' or 'resume' or 'gpt2*'

# optional generation after training
generate_after_training = True
generation_prompt = "What is the meaning of life?"
generation_max_new_tokens = 200
generation_temperature = 1.0
generation_top_k = 50

# data
dataset = "fineweb"
gradient_accumulation_steps = 1  # used to simulate larger batch sizes
batch_size = 32  # if gradient_accumulation_steps > 1, this is the micro-batch size
block_size = 128

# model
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0  # for pretraining 0 is good, for finetuning try 0.1+
bias = False  # do we use bias inside LayerNorm and Linear?

# adamw optimizer
learning_rate = 6e-4  # max learning rate
max_iters = 256  # total number of training iterations
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0  # clip gradients at this value, or disable if == 0.0

# learning rate decay settings
decay_lr = True  # whether to decay the learning rate
warmup_iters = 50  # how many steps to warm up for
lr_decay_iters = 256  # should be ~= max_iters per Chinchilla
min_lr = 6e-5  # minimum learning rate, should be ~= learning_rate/10 per Chinchilla


# tensors
name = "kron"
R = 64
attn_qkv = ((24, 32), (48, 48))
attn_proj = ((24, 32), (24, 32))
mlp_fc = ((24, 32), (48, 64))
mlp_proj = ((48, 64), (24, 32))
bias_ten = False  # do we use bias inside TensorLinear?

# name = "tt"
# attn_qkv =  ((24, 32), (48, 48))
# attn_proj =  ((24, 32), (24, 32))
# mlp_fc =  ((24, 32), (48, 64))
# mlp_proj =  ((48, 64), (24, 32))

# name = "ttm"
# attn_qkv =  ((8, 8, 12), (12, 12, 16))
# attn_proj =  ((8, 8, 12), (8, 8, 12))
# mlp_fc =  ((8, 8, 12), (12, 16, 16))
# mlp_proj =  ((12, 16, 16), (8, 8, 12))


# system
device = "cuda"
dtype = "bfloat16"
compile = False  # use PyTorch 2.0 to compile the model to be faster
# -----------------------------------------------------------------------------
# config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
# exec(open('configurator.py').read()) # overrides from command line or config file
# config = {k: globals()[k] for k in config_keys} # will be useful for logging
# -----------------------------------------------------------------------------

tokens_per_iter = gradient_accumulation_steps * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

os.makedirs(out_dir, exist_ok=True)

torch.manual_seed(1337)

torch.backends.cuda.matmul.allow_tf32 = True  # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True  # allow tf32 on cudnn

device_type = torch.device(device).type

ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}[dtype]
ctx = (
    nullcontext()
    if device_type == "cpu"
    else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
)

# poor man's data loader
data_dir = os.path.join("..", "data", dataset)
epoch = 0
train_pos = 0


def get_batch(split, sequential=False):
    global epoch, train_pos
    # We recreate np.memmap every batch to avoid a memory leak, as per
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    if split == "train":
        data = np.load(os.path.join(data_dir, "train.npy"), mmap_mode="r")
    else:
        data = np.load(os.path.join(data_dir, "val.npy"), mmap_mode="r")
    if sequential:
        ix = torch.arange(
            train_pos,
            min(train_pos + batch_size * block_size, len(data) - 1),
            block_size,
        )
        ix = ix.clamp(max=len(data) - block_size - 1)

        train_pos += batch_size * block_size
        if train_pos >= len(data) - 1:
            epoch += 1
            train_pos = 0
    else:
        ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack(
        [torch.from_numpy((data[i : i + block_size]).astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [
            torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64))
            for i in ix
        ]
    )
    if device_type == "cuda":
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = (
            x.pin_memory().to(device, non_blocking=True),
            y.pin_memory().to(device, non_blocking=True),
        )
    else:
        x, y = x.to(device), y.to(device)
    return x, y


# init these up here, can override if init_from='resume' (i.e. from a checkpoint)
iter_num = 0
best_val_loss = 1e9

# model init
model_args = {
    "n_layer": n_layer,
    "n_head": n_head,
    "n_embd": n_embd,
    "block_size": block_size,
    "bias": bias,
    "vocab_size": None,
    "dropout": dropout,
    "attn_qkv": TensorLinearConfig(name, *attn_qkv, R, bias_ten),
    "attn_proj": TensorLinearConfig(name, *attn_proj, R, bias_ten),
    "mlp_fc": TensorLinearConfig(name, *mlp_fc, R, bias_ten),
    "mlp_proj": TensorLinearConfig(name, *mlp_proj, R, bias_ten),
}  # start with model_args from command line


if init_from == "scratch":
    # init a new model from scratch
    print("Initializing a new model from scratch")
    model_args["vocab_size"] = 50304
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
elif init_from == "resume":
    print(f"Resuming training from {out_dir}")
    # resume training from a checkpoint.
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint["model_args"]
    # force these config attributes to be equal otherwise we can't even resume training
    # the rest of the attributes (e.g. dropout) can stay as desired from command line
    for k in ["n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size"]:
        model_args[k] = checkpoint_model_args[k]
    # create the model
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint["model"]
    # fix the keys of the state dictionary :(
    # honestly no idea how checkpoints sometimes get this prefix, have to debug more
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint["iter_num"]
    best_val_loss = checkpoint["best_val_loss"]
else:
    raise RuntimeError(f"Incorrect init option {init_from} provided")
# crop down the model block size if desired, using model surgery
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args["block_size"] = (
        block_size  # so that the checkpoint will have the right value
    )
model.to(device)

# optimizer
optimizer = model.configure_optimizers(
    weight_decay, learning_rate, (beta1, beta2), device_type
)
if init_from == "resume":
    optimizer.load_state_dict(checkpoint["optimizer"])
checkpoint = None  # free up memory

# compile the model
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model
    model = torch.compile(model)  # requires PyTorch 2.0


# helps estimate an arbitrarily accurate loss over either split using many batches
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


# learning rate decay scheduler (cosine with warmup)
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)


# training loop
X, Y = get_batch("train", sequential=True)  # fetch the very first batch
t0 = time.time()
local_iter_num = 0  # number of iterations in the lifetime of this process
running_mfu = -1.0
progress = tqdm(
    total=max_iters,
    initial=iter_num,
    desc="Training",
    unit="iter",
    dynamic_ncols=True,
    disable=eval_only,
)
while True:
    # determine and set the learning rate for this iteration
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # evaluate the loss on train/val sets and write checkpoints
    if iter_num % eval_interval == 0:
        losses = estimate_loss()
        tqdm.write(
            f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, mfu {running_mfu * 100}"
        )
        if losses["val"] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses["val"]
            if iter_num > 0:
                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_args": model_args,
                    "iter_num": iter_num,
                    "best_val_loss": best_val_loss,
                    # 'config': config,
                }
                tqdm.write(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, "ckpt.pt"))
    if iter_num == 0 and eval_only:
        break

    # forward backward update, with optional gradient accumulation to simulate larger batch size
    # and using the GradScaler if data type is float16
    for micro_step in range(gradient_accumulation_steps):
        with ctx:
            logits, loss = model(X, Y)
            loss = (
                loss / gradient_accumulation_steps
            )  # scale the loss to account for gradient accumulation
        # immediately async prefetch next batch while model is doing the forward pass on the GPU
        X, Y = get_batch("train", sequential=True)
        # backward pass, with gradient scaling if training in fp16
        loss.backward()
    # clip the gradient
    if grad_clip != 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # step the optimizer
    optimizer.step()
    # flush the gradients as soon as we can, no need for this memory anymore
    optimizer.zero_grad(set_to_none=True)

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0:
        # get loss as float. note: this is a CPU-GPU sync point
        # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
        lossf = loss.item() * gradient_accumulation_steps
        if local_iter_num >= 5:  # let the training loop settle a bit
            mfu = model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
        progress.set_postfix(
            loss=f"{lossf:.4f}",
            time=f"{dt * 1000:.2f}ms",
            mfu=f"{running_mfu * 100:.2f}%",
            epoch=epoch + 1,
            refresh=False,
        )
    iter_num += 1
    local_iter_num += 1
    progress.update(1)

    # termination conditions
    if iter_num >= max_iters:
        break

progress.close()

# optional text generation using the final model and the dataset's GPT-2 tokenizer
if generate_after_training:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    prompt_ids = enc.encode_ordinary(generation_prompt) or [enc.eot_token]
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    model.eval()
    with torch.inference_mode(), ctx:
        generated = model.generate(
            prompt,
            max_new_tokens=generation_max_new_tokens,
            temperature=generation_temperature,
            top_k=generation_top_k,
        )
    print("\nGenerated text:\n" + enc.decode(generated[0].tolist()))
