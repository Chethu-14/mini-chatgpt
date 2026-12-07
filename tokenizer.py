class Tokenizer:

    def __init__(self, text):

        self.chars = sorted(list(set(text)))

        self.char_to_id = {
            ch: i for i, ch in enumerate(self.chars)
        }

        self.id_to_char = {
            i: ch for i, ch in enumerate(self.chars)
        }

    def encode(self, text):

        return [self.char_to_id[ch] for ch in text]

    def decode(self, ids):

        return ''.join(self.id_to_char[i] for i in ids)

    
from pathlib import Path

# Dataset path
DATA_PATH = Path("data/input.txt")

# Read raw text
text = DATA_PATH.read_text(encoding="utf-8")

# Create vocabulary of unique characters
chars = sorted(list(set(text)))

# Character to integer
stoi = {ch: i for i, ch in enumerate(chars)}

# Integer to character
itos = {i: ch for ch, i in stoi.items()}

# Encoding: text to numbers
def encode(text):
    return [stoi[ch] for ch in text]

# Decoding: numbers to text
def decode(numbers):
    return "".join(itos[i] for i in numbers)


# Test tokenizer
sample = "Hello"

encoded = encode(sample)
decoded = decode(encoded)

print("Original text:", sample)
print("Encoded:", encoded)
print("Decoded:", decoded)

print("Vocabulary size:", len(chars))
