
import torch
from pathlib import Path

from model import GPTLanguageModel
from tokenizer import decode

# Select device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load trained model
checkpoint = torch.load(
    "models/mini_gpt.pth",
    map_location=device,
    weights_only=False
)

# Restore vocabulary
chars = checkpoint["chars"]
vocab_size = checkpoint["vocab_size"]

stoi = {ch: i for i, ch in enumerate(chars)}

# Create model
model = GPTLanguageModel(vocab_size).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Mini GPT loaded successfully!")
print("Device:", device)

# Generate text
prompt = "Artificial intelligence"

# Convert prompt into tokens
context = torch.tensor(
    [[stoi[ch] for ch in prompt]],
    dtype=torch.long,
    device=device
)

# Generate output
with torch.no_grad():
    generated = model.generate(
        context,
        max_new_tokens=200
    )

# Decode generated tokens
output = decode(generated[0].tolist())

print("\nGenerated text:")
print(output)
