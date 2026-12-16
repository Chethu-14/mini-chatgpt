
from pathlib import Path

# Read training dataset
text = Path("data/input.txt").read_text(encoding="utf-8")

# Automatically create vocabulary
chars = sorted(list(set(text)))

# Vocabulary size
vocab_size = len(chars)

# Character-to-index mapping
stoi = {ch: i for i, ch in enumerate(chars)}

# Index-to-character mapping
itos = {i: ch for i, ch in enumerate(chars)}


def encode(text):
    return [stoi[ch] for ch in text]


def decode(indices):
    return ''.join([itos[i] for i in indices])
