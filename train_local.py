"""Quick local CPU training for BDH — minimal config to get a checkpoint fast."""
import os
import sys
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import requests

sys.path.insert(0, os.path.dirname(__file__))
import bdh

device = torch.device("cpu")
torch.manual_seed(1337)

# Download data
input_file = os.path.join(os.path.dirname(__file__), "input.txt")
if not os.path.exists(input_file):
    print("Downloading Tiny Shakespeare...")
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    with open(input_file, "w") as f:
        f.write(requests.get(url).text)
    print(f"Downloaded {os.path.getsize(input_file)} bytes")

# Train with minimal settings for CPU
config = bdh.BDHConfig()
model = bdh.BDH(config)
total_params = sum(p.numel() for p in model.parameters())
print(f"Params: {total_params:,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)

BLOCK_SIZE = 64   # Very short sequences for speed
BATCH_SIZE = 4    # Tiny batch
MAX_ITERS = 50    # Just enough to move weights away from random

data = np.memmap(input_file, dtype=np.uint8, mode="r")
train_data = data[: int(0.9 * len(data))]

loss_acc = 0
loss_steps = 0
start = time.time()

for step in range(MAX_ITERS):
    ix = torch.randint(len(train_data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack(
        [torch.from_numpy(train_data[i : i + BLOCK_SIZE].astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [
            torch.from_numpy(train_data[i + 1 : i + 1 + BLOCK_SIZE].astype(np.int64))
            for i in ix
        ]
    )

    logits, loss = model(x, y)
    loss_acc += loss.item()
    loss_steps += 1
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    if step % 10 == 0:
        elapsed = time.time() - start
        avg = loss_acc / loss_steps
        print(f"Step {step}/{MAX_ITERS} loss={avg:.3f} ({elapsed:.0f}s)")
        loss_acc = 0
        loss_steps = 0

elapsed = time.time() - start
print(f"Training done in {elapsed:.0f}s, final loss={loss.item():.3f}")

# Save
ckpt_dir = os.path.join(os.path.dirname(__file__), "checkpoints")
os.makedirs(ckpt_dir, exist_ok=True)
ckpt_path = os.path.join(ckpt_dir, "bdh_checkpoint.pt")
torch.save(model.state_dict(), ckpt_path)
print(f"Checkpoint saved to {ckpt_path}")

# Quick generation test
model.eval()
prompt = torch.tensor(bytearray("To be or ", "utf-8"), dtype=torch.long).unsqueeze(0)
ret = model.generate(prompt, max_new_tokens=80, top_k=5)
decoded = bytes(ret.to(torch.uint8).squeeze(0)).decode(errors="backslashreplace")
print(f"Sample: {decoded}")
print("Done! For proper training, use notebooks/train_and_benchmark.py on Kaggle with GPU.")
