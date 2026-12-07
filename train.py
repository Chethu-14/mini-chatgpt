
import torch
import torch.nn as nn
from pathlib import Path

from tokenizer import chars, encode, decode
from model import GPTLanguageModel, block_size

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Convert text into numerical data
text = Path("data/input.txt").read_text(encoding="utf-8")

data = torch.tensor(
    encode(text),
    dtype=torch.long
)

# 90% training, 10% validation
split = int(0.9 * len(data))

train_data = data[:split]
val_data = data[split:]

# Training settings
batch_size = 64
max_iters = 3000
eval_interval = 300
learning_rate = 0.001

# Create batches
def get_batch(split):
    source = train_data if split == "train" else val_data

    ix = torch.randint(
        len(source) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + block_size + 1] for i in ix
    ])

    return x.to(device), y.to(device)


# Create model
vocab_size = len(chars)

model = GPTLanguageModel(vocab_size).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# Evaluate loss
@torch.no_grad()
def estimate_loss():
    model.eval()

    results = {}

    for split_name in ["train", "val"]:
        losses = []

        for _ in range(20):
            X, Y = get_batch(split_name)

            logits, loss = model(X, Y)
            losses.append(loss.item())

        results[split_name] = sum(losses) / len(losses)

    model.train()

    return results


# Training loop
for iteration in range(max_iters):

    if iteration % eval_interval == 0:
        losses = estimate_loss()

        print(
            f"Step {iteration}: "
            f"Train loss {losses['train']:.4f}, "
            f"Validation loss {losses['val']:.4f}"
        )

    X, Y = get_batch("train")

    logits, loss = model(X, Y)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()


# Save model
Path("models").mkdir(exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "chars": chars
    },
    "models/mini_gpt.pth"
)

print("Training completed!")
print("Model saved successfully!")
